import numpy as np
import os
from torch.utils.data import Dataset
import rpcm
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.sat_utils import get_file_id, rescale_rpc, read_dict_from_json
import shutil
from scene.dataset_readers import storePly
import geo
import iio
import json
import helper_function


class SatelliteRGBDepthDataset(Dataset):
    """Fit training and test cameras and initialize a sparse RGB cloud."""

    def __init__(self, json_dir, img_dir, out_dir, img_downscale=1.0, scale=1.0, origin=None):
        self.json_dir = os.path.abspath(json_dir)
        self.img_dir = os.path.abspath(img_dir)
        self.out_dir = os.path.abspath(out_dir)
        self.img_downscale = float(img_downscale)
        self.scale = float(scale)
        self.origin = None if origin is None else np.asarray(origin, dtype=np.float64)
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("scale must be finite and positive")

        self.images = {}
        self.image_paths = {}
        self.image_names = {}
        self.cam_dicts = []
        self.sun_dirs = {}
        self.bound_points = {}

        assert os.path.exists(json_dir), f"root_dir {json_dir} does not exist"
        assert os.path.exists(img_dir), f"img_dir {img_dir} does not exist"
        os.makedirs(self.out_dir, exist_ok=True)

        self.load_splits()

    def load_splits(self):
        self.load_split("train")
        self.load_split("val")

    def load_split(self, split_type="train"):
        file_name = "train.txt" if split_type == "train" else "test.txt"
        file_path = os.path.join(self.json_dir, file_name)

        copy_path = os.path.join(self.out_dir, file_name)
        shutil.copy2(file_path, copy_path)
        with open(file_path, "r") as f:
            json_files = f.read().splitlines()

        json_files = [jf for jf in json_files if jf.strip()]
        json_file_paths = [os.path.join(self.json_dir, json_p) for json_p in json_files]

        self.load_data(json_file_paths, verbose=True)

        if split_type == "train":
            tie_points_path = os.path.join(self.json_dir, "pts3d.npy")
            tie_points = np.load(tie_points_path) if os.path.exists(tie_points_path) else None
            self.load_sparse_point(json_file_paths, tie_points, is_training=True)
        else:
            self.load_sparse_point(json_file_paths, tie_points=None, is_training=False)

    def load_data(self, json_files, verbose=False):
        all_cam_centers = []

        for idx, json_path in enumerate(json_files):
            if not (os.path.exists(json_path) and os.path.isfile(json_path)):
                if verbose:
                    print(f"{json_path} does not exist or is not a file, hence skipped")
                continue

            metadata = read_dict_from_json(json_path)
            img_path = os.path.join(self.img_dir, metadata["img"])
            img_id = get_file_id(metadata["img"])

            self.image_paths[img_id] = img_path
            self.image_names[img_id] = img_id

            height = int(metadata["height"] // self.img_downscale)
            width = int(metadata["width"] // self.img_downscale)
            rpc = rescale_rpc(rpcm.RPCModel(metadata["rpc"], dict_format="rpcm"), 1.0 / self.img_downscale)
            mean_alt = (metadata["max_alt"] + metadata["min_alt"]) / 2

            if "IARPA" in json_path:
                cam_center = self._get_image_center_point(width, height, rpc, alt=0)
            else:
                cam_center = self._get_image_center_point(width, height, rpc, alt=mean_alt)

            all_cam_centers.append(cam_center)

            sun_dir = self._calculate_sun_direction(
                float(metadata["sun_elevation"]), float(metadata["sun_azimuth"])
            )
            self.sun_dirs[img_id] = sun_dir

            if verbose:
                print(f"Image {img_id} loaded ({idx + 1} / {len(json_files)})")

        if self.origin is None:
            center = self._compute_scene_origin(all_cam_centers)
            self.origin = center

    def load_sparse_point(self, json_files, tie_points=None, is_training=True):
        if is_training:
            all_bounds = []
            all_pts3d_sparse = []
            all_colors = []

        for idx, json_path in enumerate(json_files):
            metadata = read_dict_from_json(json_path)
            img_id = get_file_id(metadata["img"])

            rpc = rescale_rpc(rpcm.RPCModel(metadata["rpc"], dict_format="rpcm"), 1.0 / self.img_downscale)

            image = iio.read(self.image_paths[img_id]) / 255.0
            self.images[img_id] = image

            min_alt, max_alt = float(metadata["min_alt"]), float(metadata["max_alt"])

            height, width = image.shape[:2]
            cols, rows = np.meshgrid(np.arange(0, width, step=10), np.arange(0, height, step=10))

            xyzs, uvs = self._get_sampled_3d_points(cols, rows, rpc, min_alt, max_alt)

            xyzs = geo.ecef_to_enu(
                xyzs[:, 0], xyzs[:, 1], xyzs[:, 2], self.origin[1], self.origin[0], self.origin[2]
            )
            xyzs = xyzs / self.scale

            K, R, T, FovX, FovY, reprojection_error = self._compute_camera_parameters(
                xyzs, uvs, width, height, image.shape
            )
            print(f"{img_id} RPC reprojection RMS: {reprojection_error:.5f} px")

            bound_points = self._get_camera_bounds(rpc, min_alt, max_alt, height, width)
            bound_world = (
                geo.ecef_to_enu(
                    bound_points[:, 0],
                    bound_points[:, 1],
                    bound_points[:, 2],
                    self.origin[1],
                    self.origin[0],
                    self.origin[2],
                )
                / self.scale
            )

            cam_far = np.matmul(R, bound_world.T) + T.reshape(3, 1)
            near = np.min(cam_far[2, :])
            far = np.max(cam_far[2, :])

            if is_training:
                pts3d_sparse, colors = self._extract_sparse_points(metadata, tie_points, img_id)

                all_pts3d_sparse.append(pts3d_sparse)
                all_colors.append(colors)
                all_bounds.append(bound_world)

            cam_dict = self._create_camera_dict(img_id, width, height, near, far, R, T, FovY, FovX)
            cam_dict["skew_px"] = float(K[0, 1])
            self.cam_dicts.append(cam_dict)

        if is_training:
            all_bounds = np.vstack(all_bounds)
            self.min_world = all_bounds.min(axis=0)
            self.max_world = all_bounds.max(axis=0)
            scene = {
                "radius": 500,
                "origin": self.origin.tolist(),
                "scale": self.scale,
                "min_world": self.min_world.tolist(),
                "max_world": self.max_world.tolist(),
            }
            with open(os.path.join(self.out_dir, "scene.json"), "w") as f:
                json.dump(scene, f)
            self.process_sparse_points(all_pts3d_sparse, all_colors)

        output_path = os.path.join(self.out_dir, "cam.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.cam_dicts, f, ensure_ascii=False, indent=2)

    def _get_image_center_point(self, width, height, rpc, alt=0.0):
        center_col = round(width / 2)
        center_row = round(height / 2)
        return helper_function.get_cam_center(center_col, center_row, rpc, alt)

    def _calculate_sun_direction(self, sun_elevation, sun_azimuth):
        return helper_function.get_sun_position(sun_elevation, sun_azimuth, 1)

    def _compute_scene_origin(self, cam_centers):
        return helper_function.compute_scene_origin(cam_centers)

    def _get_sampled_3d_points(self, cols, rows, rpc, min_alt, max_alt):
        return helper_function.get_3D_points(cols.flatten(), rows.flatten(), rpc, min_alt, max_alt)

    def _compute_camera_parameters(self, xyzs, uvs, width, height, image_shape):
        return helper_function.calibrate_full_K(xyzs, uvs, width, height, image_shape)

    def _get_camera_bounds(self, rpc, min_alt, max_alt, height, width):
        return helper_function.get_bound_points(rpc, min_alt, max_alt, height, width)

    def _extract_sparse_points(self, metadata, tie_points, img_id):
        if "keypoints" not in metadata:
            return [], []

        pts2d = np.array(metadata["keypoints"]["2d_coordinates"]) / self.img_downscale
        pts3d = np.asarray(tie_points[metadata["keypoints"]["pts3d_indices"], :], dtype=np.float64)

        pts3d = (
            geo.ecef_to_enu(
                pts3d[:, 0], pts3d[:, 1], pts3d[:, 2], self.origin[1], self.origin[0], self.origin[2]
            )
            / self.scale
        )

        colors = helper_function.bilinear_interpolation(self.images[img_id], pts2d)

        return pts3d, colors

    def _create_camera_dict(self, img_id, width, height, near, far, R, T, FovY, FovX):
        return {
            "image_path": os.path.basename(self.image_paths[img_id]),
            "image_name": self.image_names[img_id],
            "width": int(width),
            "height": int(height),
            "near": float(near),
            "far": float(far),
            "R": R.T.tolist() if isinstance(R.T, np.ndarray) else R.T,
            "T": T.tolist() if isinstance(T, np.ndarray) else T,
            "FovY": float(FovY),
            "FovX": float(FovX),
            "sun_position": (
                self.sun_dirs[img_id].tolist()
                if isinstance(self.sun_dirs[img_id], np.ndarray)
                else self.sun_dirs[img_id]
            ),
        }

    def process_sparse_points(self, all_pts3d_sparse, all_colors):
        if not all_pts3d_sparse:
            return

        all_pts3d_sparse = np.vstack(all_pts3d_sparse)
        all_colors = np.vstack(all_colors)

        matrix = np.concatenate((all_pts3d_sparse, all_colors), axis=1)

        result_matrix = helper_function.find_duplicate_rows_and_calculate_group_mean(matrix)

        if result_matrix is not None:
            all_pts3d_sparse = result_matrix[:, :3]
            all_colors = result_matrix[:, 3:6]
            all_colors = np.clip(all_colors * 255, 0, 255).astype(np.uint8)

        if all_pts3d_sparse.size != 0:
            mask = np.all((all_pts3d_sparse >= self.min_world) & (all_pts3d_sparse <= self.max_world), axis=1)
            all_pts3d_sparse = all_pts3d_sparse[mask]
            all_colors = all_colors[mask]

            self.ply_path = os.path.join(self.out_dir, f"points3D.ply")

            storePly(self.ply_path, all_pts3d_sparse, all_colors)

        return all_pts3d_sparse, all_colors


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare training data from RPC metadata")
    parser.add_argument("--root_dir", type=str, required=True, help="Root directory containing the dataset")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale factor for processing")
    parser.add_argument("--output_dir", default=None, help="Directory for the preprocessed files")
    args = parser.parse_args()

    scale = args.scale
    json_dir = os.path.join(args.root_dir, "crops_rpcs_ba")
    image_path = os.path.join(args.root_dir, "RGB-crops")
    output_path = args.output_dir or os.path.join(args.root_dir, "Pinhole_K")

    dataset = SatelliteRGBDepthDataset(
        json_dir=json_dir, img_dir=image_path, out_dir=output_path, scale=scale
    )
