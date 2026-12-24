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

import os, iio, json
from PIL import Image
from typing import NamedTuple
from utils.graphics_utils import BasicPointCloud
from plyfile import PlyData, PlyElement
import numpy as np


class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    sun_position: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    depth: np.array = None
    depth_weight: np.array = None
    mask: np.array = None
    near: float = 1e5
    far: float = 1e5
    shadow: np.array = None
    skew_px: float = 0.0


class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str
    scale: float = 1.0
    origin: np.array = None


def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata["vertex"]
    positions = np.vstack([vertices["x"], vertices["y"], vertices["z"]]).T
    colors = np.vstack([vertices["red"], vertices["green"], vertices["blue"]]).T / 255.0
    normals = np.vstack([vertices["nx"], vertices["ny"], vertices["nz"]]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def storePly(path, xyz, rgb):
    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("nx", "f4"),
        ("ny", "f4"),
        ("nz", "f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]

    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    vertex_element = PlyElement.describe(elements, "vertex")
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def readRPCSceneInfo(path, images, eval):
    with open(os.path.join(path, "Pinhole_K/cam.json"), "r") as camera_dicts:
        camera_dicts = json.load(camera_dicts)
    cam_infos = []
    for n, camera_dict in enumerate(camera_dicts):
        img_path = os.path.join(path, "RGB-crops", os.path.basename(camera_dict["image_path"]))
        img = iio.read(img_path) / 255.0
        shadow_path = img_path[:-4] + "_shadow.tif"
        if os.path.exists(shadow_path):
            shadow_priori = Image.open(shadow_path).convert("L")
        else:
            img_shape = img.shape[:2]
            shadow_priori = Image.fromarray(np.ones(img_shape, dtype=np.uint8))
        cam_info = CameraInfo(
            uid=None,
            image=img,
            image_path=img_path,
            shadow=shadow_priori,
            R=np.array(camera_dict["R"]),
            T=np.array(camera_dict["T"]),
            image_name=camera_dict["image_name"],
            FovY=camera_dict["FovY"],
            FovX=camera_dict["FovX"],
            sun_position=np.array(camera_dict["sun_position"]),
            width=camera_dict["width"],
            height=camera_dict["height"],
            near=camera_dict["near"],
            far=camera_dict["far"],
            skew_px=float(camera_dict["skew_px"]),
        )

        cam_infos.append(cam_info)

    if eval:
        with open(os.path.join(path, "Pinhole_K/train.txt"), "r") as trainsplit:
            trainsplit = trainsplit.read().splitlines()
            trainsplit = [x.replace(".json", "") for x in trainsplit]
        with open(os.path.join(path, "Pinhole_K/test.txt"), "r") as testsplit:
            testsplit = testsplit.read().splitlines()
            testsplit = [x.replace(".json", "") for x in testsplit]
        train_cam_infos = []
        test_cam_infos = []
        for caminfo in cam_infos:
            if caminfo.image_name in trainsplit:
                train_cam_infos.append(caminfo)
            elif caminfo.image_name in testsplit:
                test_cam_infos.append(caminfo)
            else:
                raise RuntimeError("Image not in train or test split!")
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []
    with open(os.path.join(path, "Pinhole_K/scene.json"), "r") as scene_path:
        scene_in = json.load(scene_path)
    ply_path = os.path.join(path, "Pinhole_K/points3D.ply")
    pcd = fetchPly(ply_path)
    scene_entry = {"radius": scene_in["radius"]}
    scene_info = SceneInfo(
        point_cloud=pcd,
        train_cameras=train_cam_infos,
        test_cameras=test_cam_infos,
        nerf_normalization=scene_entry,
        ply_path=ply_path,
        origin=np.array(scene_in["origin"]),
        scale=scene_in["scale"],
    )

    return scene_info


sceneLoadTypeCallbacks = {"RPC": readRPCSceneInfo}
