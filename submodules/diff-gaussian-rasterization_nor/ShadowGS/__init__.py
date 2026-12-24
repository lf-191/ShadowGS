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

from typing import NamedTuple
import torch.nn as nn
import torch
from . import _C


def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.cpu().clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]
    return tuple(copied_tensors)


def rasterize_gaussians(
    means3D,
    means2D,
    sh,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    incidents,
    direct_light_env_light,
    visibility,
    raster_settings,
):
    return _RasterizeGaussians.apply(
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        incidents,
        direct_light_env_light,
        visibility,
        raster_settings,
    )


class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        incidents,
        direct_light_env_light,
        visibility,
        raster_settings,
    ):
        args = (
            raster_settings.bg,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            incidents,
            direct_light_env_light,
            visibility,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.skew_ratio,
            raster_settings.kernel_size,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.sample_num,
            raster_settings.sun_dir,
            raster_settings.is_training,
            raster_settings.prefiltered,
            raster_settings.geo_reg,
            raster_settings.require_depth,
            raster_settings.visibility_only,
            raster_settings.debug,
        )

        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                (
                    num_rendered,
                    color,
                    coord,
                    mcoord,
                    alpha,
                    normal,
                    depth,
                    mdepth,
                    distortion,
                    radii,
                    brdf,
                    geomBuffer,
                    binningBuffer,
                    imgBuffer,
                ) = _C.rasterize_gaussians(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            (
                num_rendered,
                color,
                coord,
                mcoord,
                alpha,
                normal,
                depth,
                mdepth,
                distortion,
                radii,
                brdf,
                geomBuffer,
                binningBuffer,
                imgBuffer,
            ) = _C.rasterize_gaussians(*args)

        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.save_for_backward(
            colors_precomp,
            means3D,
            scales,
            rotations,
            cov3Ds_precomp,
            incidents,
            direct_light_env_light,
            visibility,
            normal,
            radii,
            sh,
            geomBuffer,
            binningBuffer,
            imgBuffer,
            alpha,
        )
        return color, radii, coord, mcoord, depth, mdepth, alpha, normal, distortion, brdf

    @staticmethod
    def backward(
        ctx,
        grad_color,
        grad_radii,
        grad_coord,
        grad_mcoord,
        grad_depth,
        grad_mdepth,
        grad_alpha,
        grad_normal,
        grad_distortion,
        grad_brdf,
    ):
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        (
            colors_precomp,
            means3D,
            scales,
            rotations,
            cov3Ds_precomp,
            incidents,
            direct_light_env_light,
            visibility,
            normal,
            radii,
            sh,
            geomBuffer,
            binningBuffer,
            imgBuffer,
            alpha,
        ) = ctx.saved_tensors

        args = (
            raster_settings.bg,
            means3D,
            radii,
            colors_precomp,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            incidents,
            direct_light_env_light,
            visibility,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.skew_ratio,
            raster_settings.kernel_size,
            grad_color,
            grad_coord,
            grad_mcoord,
            grad_depth,
            grad_mdepth,
            grad_alpha,
            grad_normal,
            grad_distortion,
            grad_brdf,
            normal,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.sample_num,
            raster_settings.sun_dir,
            raster_settings.is_training,
            geomBuffer,
            num_rendered,
            binningBuffer,
            imgBuffer,
            alpha,
            raster_settings.geo_reg,
            raster_settings.require_depth,
            raster_settings.visibility_only,
            raster_settings.debug,
        )

        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                (
                    grad_means2D,
                    grad_colors_precomp,
                    grad_opacities,
                    grad_means3D,
                    grad_cov3Ds_precomp,
                    grad_incidents,
                    grad_direct_light_env_light,
                    grad_visibility,
                    grad_sh,
                    grad_scales,
                    grad_rotations,
                ) = _C.rasterize_gaussians_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
            (
                grad_means2D,
                grad_colors_precomp,
                grad_opacities,
                grad_means3D,
                grad_cov3Ds_precomp,
                grad_incidents,
                grad_direct_light_env_light,
                grad_visibility,
                grad_sh,
                grad_scales,
                grad_rotations,
            ) = _C.rasterize_gaussians_backward(*args)
        if raster_settings.visibility_only:
            grad_sh = grad_colors_precomp = grad_incidents = grad_direct_light_env_light = None
        grads = (
            grad_means3D,
            grad_means2D,
            grad_sh,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            grad_incidents,
            grad_direct_light_env_light,
            grad_visibility,
            None,
        )

        return grads


class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    kernel_size: float
    bg: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    sun_dir: torch.Tensor
    sh_degree: int
    sample_num: int
    campos: torch.Tensor
    prefiltered: bool
    require_depth: bool
    geo_reg: bool
    debug: bool
    is_training: bool
    skew_ratio: float = 0.0
    visibility_only: bool = False


class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(positions, raster_settings.viewmatrix, raster_settings.projmatrix)

        return visible

    def forward(
        self,
        means3D,
        means2D,
        opacities,
        shs=None,
        colors_precomp=None,
        scales=None,
        rotations=None,
        cov3D_precomp=None,
        incidents=None,
        direct_light_env_light=None,
        visibility=None,
    ):
        raster_settings = self.raster_settings

        if not raster_settings.visibility_only and (
            (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None)
        ):
            raise Exception("Please provide excatly one of either SHs or precomputed colors!")

        if ((scales is None or rotations is None) and cov3D_precomp is None) or (
            (scales is not None or rotations is not None) and cov3D_precomp is not None
        ):
            raise Exception(
                "Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!"
            )

        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])
        if incidents is None:
            incidents = torch.Tensor([])
        direct_shs = (
            means3D.new_empty((0, 0, 0))
            if direct_light_env_light is None
            else direct_light_env_light.get_env_shs
        )
        if visibility is None:
            visibility = torch.Tensor([])

        return rasterize_gaussians(
            means3D,
            means2D,
            shs,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3D_precomp,
            incidents,
            direct_shs,
            visibility,
            raster_settings,
        )

    def integrate(
        self,
        points3D,
        means3D,
        means2D,
        opacities,
        shs=None,
        colors_precomp=None,
        scales=None,
        rotations=None,
        cov3D_precomp=None,
        view2gaussian_precomp=None,
    ):
        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception("Please provide excatly one of either SHs or precomputed colors!")

        if ((scales is None or rotations is None) and cov3D_precomp is None) or (
            (scales is not None or rotations is not None) and cov3D_precomp is not None
        ):
            raise Exception(
                "Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!"
            )

        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])

        if view2gaussian_precomp is None:
            view2gaussian_precomp = torch.Tensor([])

        subpixel_offset = torch.zeros(
            (int(raster_settings.image_height), int(raster_settings.image_width), 2),
            dtype=torch.float32,
            device="cuda",
        )

        args = (
            raster_settings.bg,
            points3D,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3D_precomp,
            view2gaussian_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            0.0,
            subpixel_offset,
            raster_settings.image_height,
            raster_settings.image_width,
            shs,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug,
        )

        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                (
                    num_rendered,
                    color,
                    alpha_integrated,
                    color_integrated,
                    radii,
                    geomBuffer,
                    binningBuffer,
                    imgBuffer,
                ) = _C.integrate_gaussians_to_points(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            (
                num_rendered,
                color,
                alpha_integrated,
                color_integrated,
                point_coordinate,
                point_sdf,
                radii,
                geomBuffer,
                binningBuffer,
                imgBuffer,
            ) = _C.integrate_gaussians_to_points(*args)

        return color, alpha_integrated, color_integrated, point_coordinate, point_sdf, radii
