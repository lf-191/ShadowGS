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

from scene.cameras import SatCamera
import torch
from utils.general_utils import PILtoTorch


def loadsatCam(args, id, cam_info, resolution_scale):
    resolution = (cam_info.width, cam_info.height)
    loaded_mask = None
    gt_image = torch.from_numpy(cam_info.image).permute(2, 0, 1).float()
    gt_shadow = PILtoTorch(cam_info.shadow, resolution)
    return SatCamera(
        colmap_id=cam_info.uid,
        R=cam_info.R,
        T=cam_info.T,
        FoVx=cam_info.FovX,
        FoVy=cam_info.FovY,
        image=gt_image,
        gt_alpha_mask=loaded_mask,
        image_name=cam_info.image_name,
        uid=id,
        data_device=args.data_device,
        near=cam_info.near,
        far=cam_info.far,
        sun_position=cam_info.sun_position,
        shadow=gt_shadow,
        skew_px=cam_info.skew_px * resolution[0] / cam_info.width,
    )


def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    camera_list = []

    for id, c in enumerate(cam_infos):
        camera_list.append(loadsatCam(args, id, c, resolution_scale))

    return camera_list
