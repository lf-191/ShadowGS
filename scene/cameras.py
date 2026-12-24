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

import torch
from torch import nn
import numpy as np
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
import math


class SatCamera(nn.Module):
    def __init__(
        self,
        colmap_id,
        R,
        T,
        FoVx,
        FoVy,
        image,
        gt_alpha_mask,
        image_name,
        uid,
        near,
        far,
        sun_position,
        shadow,
        trans=np.array([0.0, 0.0, 0.0]),
        scale=1.0,
        data_device="cuda",
        skew_px=0.0,
    ):
        super(SatCamera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device")
            self.data_device = torch.device("cuda")

        self.original_image = image.clamp(0.0, 1.0).to(self.data_device)
        self.image_width = self.original_image.shape[2]
        self.image_height = self.original_image.shape[1]
        self.sun_dir = torch.as_tensor(sun_position, dtype=torch.float32, device=self.data_device)
        if gt_alpha_mask is not None:
            self.gt_mask = gt_alpha_mask.to(self.data_device)
        else:
            self.gt_mask = None

        self.zfar = far
        self.znear = near

        self.trans = trans
        self.scale = scale

        # Compose the camera matrices in float64 before the CUDA conversion.
        V = np.asarray(getWorld2View2(R, T, trans, scale), dtype=np.float64)
        P = np.asarray(getProjectionMatrix(self.znear, self.zfar, self.FoVx, self.FoVy), dtype=np.float64)

        self.skew_px = float(skew_px)
        fx = self.image_width / (2 * math.tan(self.FoVx / 2))
        fy = self.image_height / (2 * math.tan(self.FoVy / 2))
        self.skew_ratio = self.skew_px / fy
        self.skew_over_fx = self.skew_px / fx
        P[0, 1] = 2.0 * self.skew_px / self.image_width
        # Align RPC pixel centers with the rasterizer grid.
        P[0, 2] += 1.0 / self.image_width
        P[1, 2] += 1.0 / self.image_height
        self.C2W = np.linalg.inv(V)
        self.world_view_transform = torch.as_tensor(V.T, dtype=torch.float32, device=self.data_device)
        self.projection_matrix = torch.as_tensor(P.T, dtype=torch.float32, device=self.data_device)
        self.full_proj_transform = torch.as_tensor((P @ V).T, dtype=torch.float32, device=self.data_device)
        self.camera_center = torch.as_tensor(
            self.C2W[:3, 3].copy(), dtype=torch.float32, device=self.data_device
        )
        self.ele_angle = self.calculate_elevation_angle()
        self.gtshadow = shadow.clamp(0.0, 1.0).to(self.data_device)
        self.range_origin = float(V[2, 3])

    def axial_depth(self, relative_range, alpha):
        if not hasattr(self, "_ray_z"):
            w, h = self.image_width, self.image_height
            x = (torch.arange(w, device=alpha.device, dtype=torch.float64) - w / 2.0) * (
                2.0 * math.tan(self.FoVx / 2.0) / w
            )
            y = (torch.arange(h, device=alpha.device, dtype=torch.float64) - h / 2.0) * (
                2.0 * math.tan(self.FoVy / 2.0) / h
            )
            self._ray_z = torch.rsqrt(
                1.0 + y[:, None].square() + (x[None, :] - self.skew_over_fx * y[:, None]).square()
            )
        return torch.where(alpha > 0.0, (relative_range.double() + self.range_origin) * self._ray_z, 0.0)

    def get_azi_ele(self):
        R = np.asarray(self.R, dtype=np.float64)

        initial_direction = np.array([0, 0, 1])
        camera_direction = R @ initial_direction

        azimuth = np.degrees(np.arctan2(camera_direction[1], camera_direction[0]))
        azimuth = azimuth + 180

        z_component_norm = np.abs(camera_direction[2]) / np.linalg.norm(camera_direction)
        angle_with_z = np.degrees(np.arccos(np.clip(z_component_norm, -1, 1)))
        elevation = 90 - angle_with_z

        elev_rad = np.radians(elevation)
        azim_rad = np.radians(azimuth)

        look_at_x = np.cos(elev_rad) * np.cos(azim_rad)
        look_at_y = np.cos(elev_rad) * np.sin(azim_rad)
        look_at_z = np.sin(elev_rad)

        camera_neg_z_axis = np.array([look_at_x, look_at_y, look_at_z])

        return camera_neg_z_axis

    def depth_to_3d(self, depth_map):
        fx = self.image_width / (2 * math.tan(self.FoVx / 2))
        fy = self.image_height / (2 * math.tan(self.FoVy / 2))
        cx = self.image_width / 2
        cy = self.image_height / 2

        height, width = depth_map.shape

        u, v = np.meshgrid(np.arange(width), np.arange(height), indexing="xy")

        x_cam = (u - cx - self.skew_ratio * (v - cy)) * depth_map / fx
        y_cam = (v - cy) * depth_map / fy
        z_cam = depth_map

        points_camera = np.stack([x_cam, y_cam, z_cam, np.ones_like(depth_map)], axis=-1)
        points_camera = points_camera.reshape(-1, 4).T

        points_world = self.C2W @ points_camera

        return points_world

    def calculate_elevation_angle(self):
        R = np.asarray(self.R, dtype=np.float64)

        initial_direction = np.array([0, 0, 1])
        camera_direction = R @ initial_direction

        z_component_norm = np.abs(camera_direction[2]) / np.linalg.norm(camera_direction)
        angle_with_z = np.degrees(np.arccos(np.clip(z_component_norm, -1, 1)))
        elevation = 90 - angle_with_z

        return elevation
