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

import math
import numpy as np
import torch
from ShadowGS import GaussianRasterizationSettings, GaussianRasterizer
from scene.cameras import SatCamera
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import depth_double_to_normal
from utils.loss_utils import l1_loss, binary_entropy, ssim
from .tracing import render_trace_alpha
from utils.sh_utils import eval_sh_coef


def sech2_P(P):
    x = 4.0 * (P - 0.56)
    return 0.9 / torch.cosh(x) ** 2


def conditional_visibility(v, a):
    """Use detached coverage as a confidence weight.
    Keep both parts of the conditional ratio differentiable.
    Empty pixels have zero weight and contribute zero gradient.
    """
    w = a.detach()
    s = v / a.clamp_min(1.e-6)
    return (w * (1. - s).abs()).sum() / w.sum().clamp_min(1.e-6)


def mask_inactive_light(incidents, sun_dir, degree):
    """Match max(L, 0) backprop while preserving the gradient at the zero initialization."""
    with torch.no_grad():
        basis = eval_sh_coef(degree, sun_dir.reshape(1, 3))
        raw = (incidents * basis.unsqueeze(-1)).sum(dim=1, keepdim=True)
    return torch.where(raw >= 0, incidents, incidents.detach())


def unpremultiply_light(vis, local, sky, coverage):
    """The albedo remains premultiplied so the final RGB carries one coverage factor."""
    denom = coverage.clamp_min(1.e-6)
    sun = torch.where(coverage > 0, (vis / denom).clamp(0., 1.), torch.ones_like(vis))
    return sun, local / denom, sky / denom


def render_visibility(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    kernel_size,
    scaling_modifier=1.0,
):
    """Compute visibility for the sun view without rendering color."""

    means3D = pc.get_xyz
    scales, opacity = pc.get_scaling_n_opacity_with_3D_filter
    sun_dir = viewpoint_camera.sun_dir
    traced = render_trace_alpha(means3D, sun_dir.repeat(means3D.shape[0], 1), pc, pipe, bg_color)
    visibility = 1 - traced["alpha"]
    settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=math.tan(viewpoint_camera.FoVx * 0.5),
        tanfovy=math.tan(viewpoint_camera.FoVy * 0.5),
        skew_ratio=viewpoint_camera.skew_ratio,
        kernel_size=kernel_size,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sun_dir=sun_dir,
        sh_degree=pc.active_sh_degree,
        sample_num=1,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        require_depth=False,
        geo_reg=False,
        debug=pipe.debug,
        is_training=True,
        visibility_only=True,
    )
    outputs = GaussianRasterizer(raster_settings=settings)(
        means3D=means3D,
        means2D=torch.zeros_like(means3D),
        opacities=opacity,
        scales=scales,
        rotations=pc.get_rotation,
        visibility=visibility,
    )
    return outputs[-1], outputs[6]


def render(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    kernel_size,
    scaling_modifier=1.0,
    geo_reg: bool = True,
    require_depth: bool = True,
    dict_params=None,
):
    direct_light_env_light = dict_params.get("env_light")

    sun_dir = viewpoint_camera.sun_dir
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    screenspace_points = (
        torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    )
    try:
        screenspace_points.retain_grad()
    except:
        pass

    is_training = True
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        kernel_size=kernel_size,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        geo_reg=geo_reg,
        require_depth=require_depth,
        debug=pipe.debug,
        skew_ratio=viewpoint_camera.skew_ratio,
        is_training=is_training,
        sample_num=1,
        sun_dir=sun_dir,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points

    scales = None
    rotations = None
    cov3D_precomp = None
    scales, opacity = pc.get_scaling_n_opacity_with_3D_filter
    rotations = pc.get_rotation

    shs = pc.get_features
    colors_precomp = None

    rays_o = means3D

    rays_d = sun_dir.repeat(means3D.shape[0], 1)
    render_pkg = render_trace_alpha(rays_o, rays_d, pc, pipe, bg_color)
    trace_visibility = 1 - render_pkg["alpha"]

    incidents = pc.get_incidents
    degree = pc.active_sh_degree
    incidents = incidents[:, :(degree + 1) ** 2, :].contiguous()
    if torch.is_grad_enabled():
        incidents = mask_inactive_light(incidents, sun_dir, degree)

    (
        rendered_image,
        radii,
        rendered_expected_coord,
        rendered_median_coord,
        rendered_expected_depth,
        rendered_median_depth,
        rendered_alpha,
        rendered_normal,
        depth_distortion,
        rendered_brdf,
    ) = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
        incidents=incidents,
        direct_light_env_light=direct_light_env_light,
        visibility=trace_visibility,
    )
    if require_depth and geo_reg:
        rendered_expected_depth = viewpoint_camera.axial_depth(rendered_expected_depth, rendered_alpha)
        rendered_median_depth = viewpoint_camera.axial_depth(rendered_median_depth, rendered_alpha)

    rendered_vis, rendered_local_lights, rendered_dir_lights, rendered_dirvis, rendered_m = (
        rendered_brdf.split([1, 3, 3, 1, 3], dim=0)
    )
    rendered_vis, rendered_local_lights, rendered_dir_lights = unpremultiply_light(
        rendered_vis, rendered_local_lights, rendered_dir_lights, rendered_alpha)
    q = sech2_P(rendered_vis)

    q_near = q * (1 - rendered_vis)

    q_sky = 1 - rendered_vis

    rendered_light = rendered_vis + q_sky * rendered_dir_lights + q_near * rendered_local_lights

    rendered = rendered_image * rendered_light
    results = {
        "render": rendered,
        "mask": rendered_alpha,
        "expected_coord": rendered_expected_coord,
        "median_coord": rendered_median_coord,
        "expected_depth": rendered_expected_depth,
        "median_depth": rendered_median_depth,
        "viewspace_points": means2D,
        "visibility_filter": radii > 0,
        "radii": radii,
        "normal": rendered_normal,
        "rendered_vis": rendered_vis,
        "rendered_albedo": rendered_image,
        "rendered_light": rendered_light,
        "rendered_m": rendered_m,
        "rendered_dirvis": rendered_dirvis,
        "near_light": q_near * rendered_local_lights,
        "sky_light": q_sky * rendered_dir_lights,
    }

    return results


def calculate_loss(
    viewpoint_cam,
    gaussians,
    render_pkg,
    iteration,
    opt,
    pipe,
    scene,
    dataset,
    bg,
    kernel_size,
    pbr_kwargs,
    visibility_filter,
):
    rendered_image: torch.Tensor
    rendered_image, rendered_vis, near_light, rendered_light, rendered_albedo = (
        render_pkg["render"],
        render_pkg["rendered_vis"],
        render_pkg["near_light"],
        render_pkg["rendered_light"],
        render_pkg["rendered_albedo"],
    )
    rendered_expected_depth: torch.Tensor = render_pkg["expected_depth"]
    rendered_median_depth: torch.Tensor = render_pkg["median_depth"]
    rendered_normal: torch.Tensor = render_pkg["normal"]
    gt_image = viewpoint_cam.original_image.cuda()

    Ll1_render = l1_loss(rendered_image, gt_image)
    tb_dict = {
        "Ll1_render": Ll1_render,
    }
    rgb_loss = (1.0 - opt.lambda_dssim) * Ll1_render + opt.lambda_dssim * (
        1.0 - ssim(rendered_image, gt_image.unsqueeze(0))
    )
    loss = rgb_loss * opt.lambda_rgb

    depth_middepth_normal = depth_double_to_normal(
        viewpoint_cam, rendered_expected_depth, rendered_median_depth
    )
    depth_ratio = 0.6
    normal_error_map = 1 - (rendered_normal.unsqueeze(0) * depth_middepth_normal).sum(dim=1)
    depth_normal_loss = (1 - depth_ratio) * normal_error_map[0].mean() + depth_ratio * normal_error_map[
        1
    ].mean()
    tb_dict["normal_loss"] = depth_normal_loss
    loss = loss + opt.lambda_depth_normal * depth_normal_loss


    if not hasattr(viewpoint_cam, "_forward_sun"):
        viewpoint_cam._forward_sun = gen_dirsun_cam(viewpoint_cam)
    dirsun_cam = viewpoint_cam._forward_sun
    dirsun_vis, coverage = render_visibility(dirsun_cam, gaussians, pipe, bg, kernel_size)

    loss_dirsun_vis = conditional_visibility(dirsun_vis, coverage)

    tb_dict["loss_dirsun_vis"] = loss_dirsun_vis
    loss = loss + opt.lambda_dirsun_vis * loss_dirsun_vis

    shadow_map_flat = rendered_vis.view(-1)

    loss_vis_entropy = binary_entropy(shadow_map_flat)
    lambda_visibility = opt.lambda_visibility
    loss = loss + lambda_visibility * loss_vis_entropy

    tb_dict["num_points"] = gaussians.get_xyz.shape[0]
    tb_dict["loss"] = loss.item()

    return loss, tb_dict


def gen_forward_cam(cam):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = cam.R.transpose()
    Rt[:3, 3] = cam.T
    Rt[3, 3] = 1.0
    C2W = np.linalg.inv(Rt)

    P_near = np.array([0, 0, cam.znear, 1.0])
    P_far = np.array([0, 0, cam.zfar, 1.0])

    P_near_world = C2W @ P_near
    P_far_world = C2W @ P_far
    R_FORWARD = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    Rt[:3, :3] = R_FORWARD

    P_near_new = Rt @ P_near_world
    P_far_new = Rt @ P_far_world

    P_near_new = P_near_new / P_near_new[3]
    P_far_new = P_far_new / P_far_new[3]

    new_near = min(P_near_new[2], P_far_new[2])
    new_far = max(P_near_new[2], P_far_new[2])
    forward_cam = SatCamera(
        100000,
        Rt[:3, :3].transpose(),
        Rt[:3, 3],
        cam.FoVx,
        cam.FoVy,
        cam.original_image,
        cam.gt_mask,
        cam.image_name,
        100000,
        new_near,
        new_far,
        cam.sun_dir,
        cam.gtshadow,
        trans=np.array([0.0, 0.0, 0.0]),
        scale=1.0,
        data_device="cuda",
        skew_px=cam.skew_px,
    )
    return forward_cam


def gen_dirsun_cam(cam):
    Rt = np.eye(4)
    Rt[:3, :3] = cam.R.transpose()
    Rt[:3, 3] = cam.T

    new_sun_dir = np.array([0.0, 0.0, 1.0])
    new_near, new_far = cam.znear, cam.zfar

    R_FORWARD = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    Rt[:3, :3] = R_FORWARD

    C2W = np.linalg.inv(Rt)
    P_near_world = C2W @ np.array([0, 0, cam.znear, 1.0])
    P_far_world = C2W @ np.array([0, 0, cam.zfar, 1.0])
    P_near_new = Rt @ P_near_world
    P_far_new = Rt @ P_far_world
    new_near = min(P_near_new[2], P_far_new[2])
    new_far = max(P_near_new[2], P_far_new[2])

    forward_cam = SatCamera(
        100000,
        Rt[:3, :3].transpose(),
        Rt[:3, 3],
        cam.FoVx,
        cam.FoVy,
        cam.original_image,
        cam.gt_mask,
        cam.image_name,
        100000,
        new_near,
        new_far,
        new_sun_dir,
        cam.gtshadow,
        trans=np.array([0.0, 0.0, 0.0]),
        scale=1.0,
        data_device="cuda",
        skew_px=cam.skew_px,
    )
    return forward_cam
