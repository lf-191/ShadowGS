import numpy as np
from utils.sat_utils import latlon_to_ecef_custom
import cv2
import warnings
from scipy.optimize import least_squares
from utils.graphics_utils import focal2fov


def compute_camera_params(xyzs, uvs, width, height, image_shape, initial_focal_length=617000):
    """Initialize with OpenCV and refine with double-precision RPC samples."""

    xyzs = np.ascontiguousarray(xyzs, dtype=np.float64)
    uvs = np.ascontiguousarray(uvs, dtype=np.float64)
    if xyzs.ndim != 2 or xyzs.shape[1] != 3 or uvs.shape != (len(xyzs), 2) or len(xyzs) < 6:
        raise ValueError("Expected matching Nx3 world and Nx2 image points (N >= 6)")
    if not np.isfinite(xyzs).all() or not np.isfinite(uvs).all():
        raise ValueError("Non-finite camera fitting samples")
    if width <= 0 or height <= 0 or initial_focal_length <= 0:
        raise ValueError("Image dimensions and initial focal length must be positive")

    camera_matrix = np.array(
        [[initial_focal_length, 0, width / 2], [0, initial_focal_length, height / 2], [0, 0, 1]],
        dtype=np.float64,
    )

    dist_coeffs = np.zeros((5, 1), dtype=np.float64)

    flags = cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_USE_INTRINSIC_GUESS

    _, camera_matrix, _, rvecs, tvecs = cv2.calibrateCamera(
        [xyzs.astype(np.float32)],
        [uvs.astype(np.float32)],
        (int(width), int(height)),
        camera_matrix,
        dist_coeffs,
        flags=flags,
    )

    K, R, T, ret = _refine_pinhole_float64(xyzs, uvs, camera_matrix, rvecs[0].ravel(), tvecs[0].ravel())

    FovY = focal2fov(K[1, 1], image_shape[0])
    FovX = focal2fov(K[0, 0], image_shape[1])

    return K, R, T, FovX, FovY, ret


def _refine_pinhole_float64(xyzs, uvs, camera_matrix, rvec, translation):
    """Fit pose, focal lengths and inverse distance in float64."""

    K = np.array(camera_matrix, dtype=np.float64, copy=True)
    tz = float(translation[2])
    radius = float(np.linalg.norm(xyzs, axis=1).max()) + 1.0
    if not np.isfinite(tz) or tz <= radius or np.any(np.diag(K)[:2] <= 0):
        raise ValueError("OpenCV initializer did not produce a positive-depth satellite camera")
    p0 = np.r_[rvec, translation[:2], K[0, 0] / tz, K[1, 1] / tz, 1.0 / tz]
    cache = {}

    def evaluate(p):
        if "p" not in cache or not np.array_equal(cache["p"], p):
            R, dR = cv2.Rodrigues(p[:3])
            rotated = xyzs @ R.T
            x, y, z = rotated.T
            tx, ty, sx, sy, q = p[3:]
            inv = 1.0 / (1.0 + q * z)
            xx, yy = x + tx, y + ty
            predicted = np.column_stack((sx * xx * inv + K[0, 2], sy * yy * inv + K[1, 2]))
            jac = np.zeros((len(xyzs), 2, 8), dtype=np.float64)
            for j in range(3):
                delta = xyzs @ dR[j].reshape(3, 3).T
                jac[:, 0, j] = sx * (delta[:, 0] * inv - xx * q * delta[:, 2] * inv**2)
                jac[:, 1, j] = sy * (delta[:, 1] * inv - yy * q * delta[:, 2] * inv**2)
            jac[:, 0, 3] = sx * inv
            jac[:, 1, 4] = sy * inv
            jac[:, 0, 5] = xx * inv
            jac[:, 1, 6] = yy * inv
            jac[:, 0, 7] = -sx * xx * z * inv**2
            jac[:, 1, 7] = -sy * yy * z * inv**2
            cache.update(p=p.copy(), residual=(predicted - uvs).ravel(), jacobian=jac.reshape(-1, 8))
        return cache

    lower = np.r_[np.full(5, -np.inf), 1e-8, 1e-8, 1e-14]
    upper = np.r_[np.full(7, np.inf), 1.0 / radius]

    def solve(start):
        return least_squares(
            lambda p: evaluate(p)["residual"],
            start,
            jac=lambda p: evaluate(p)["jacobian"],
            bounds=(lower, upper),
            x_scale=np.array([1.0, 1.0, 1.0, 100.0, 100.0, 3.0, 3.0, 1e-6]),
            max_nfev=150,
            ftol=1e-10,
            xtol=1e-11,
            gtol=1e-7,
        )

    solution = solve(p0)
    if not solution.success or not np.isfinite(solution.x).all():
        raise RuntimeError(f"Float64 fitting did not converge: {solution.message}")
    trial_R = cv2.Rodrigues(solution.x[:3])[0]
    trial_depth = xyzs @ trial_R[2] + 1.0 / solution.x[7]
    if solution.x[7] < 1e-12 or np.float32(trial_depth.min()) >= np.float32(trial_depth.max()):
        # Keep near and far distinct at raster precision.
        warnings.warn(
            "Fit approaches infinite distance. Limiting distance to "
            "10 times the OpenCV initializer for float32 training compatibility.",
            RuntimeWarning,
        )
        lower[7] = 1.0 / (10.0 * tz)
        start = solution.x.copy()
        start[7] = max(start[7], lower[7] * (1.0 + 1e-6))
        solution = solve(start)
        if not solution.success or not np.isfinite(solution.x).all():
            raise RuntimeError(f"Finite-distance fitting failed: {solution.message}")
    p = solution.x
    K[0, 0], K[1, 1] = p[5] / p[7], p[6] / p[7]
    R = cv2.Rodrigues(p[:3])[0]
    T = np.r_[p[3:5], 1.0 / p[7]]
    camera_points = xyzs @ R.T + T
    if not np.isfinite(camera_points).all() or np.any(camera_points[:, 2] <= 0):
        raise RuntimeError("Invalid fitted camera depths")
    if np.float32(camera_points[:, 2].min()) >= np.float32(camera_points[:, 2].max()):
        raise RuntimeError("Fitted depth range collapses in float32; camera cannot be exported")
    predicted = camera_points[:, :2] / camera_points[:, 2, None]
    predicted = predicted * np.diag(K)[:2] + K[:2, 2]
    rms = float(np.sqrt(np.mean(np.sum((predicted - uvs) ** 2, axis=1))))
    return K, R, T, rms


def get_3D_points(cols, rows, rpc, min_alt, max_alt):
    cols = np.asarray(cols, dtype=np.float64).ravel()
    rows = np.asarray(rows, dtype=np.float64).ravel()
    if cols.size == 0 or cols.shape != rows.shape:
        raise ValueError("Expected matching nonempty column and row samples")
    min_alt, max_alt = float(min_alt), float(max_alt)
    if not np.isfinite([min_alt, max_alt]).all() or max_alt <= min_alt:
        raise ValueError("RPC fitting requires finite min_alt < max_alt")

    altitude_step = int((max_alt - min_alt) / 10)
    altitude_sequence = (
        np.arange(min_alt, max_alt, altitude_step, dtype=np.float64)
        if altitude_step > 0
        else np.linspace(min_alt, max_alt, 10, endpoint=False, dtype=np.float64)
    )

    num_pixels = cols.shape[0]
    num_altitudes = len(altitude_sequence)

    cols_expanded = np.tile(cols, num_altitudes)
    rows_expanded = np.tile(rows, num_altitudes)
    alt_array = np.repeat(altitude_sequence, num_pixels)

    lons, lats = rpc.localization(cols_expanded, rows_expanded, alt_array)

    x_coords, y_coords, z_coords = latlon_to_ecef_custom(lats, lons, alt_array)

    xyz = np.vstack([x_coords, y_coords, z_coords]).T
    uv = np.vstack([cols_expanded, rows_expanded]).T

    xyzs = np.asarray(xyz, dtype=np.float64)
    uvs = np.asarray(uv, dtype=np.float64)

    return xyzs, uvs


def get_bound_points(rpc, min_altitude, max_altitude, height, width):
    boundary_points = []

    for u in [0, width - 1]:
        for v in [0, height - 1]:
            for alt in [min_altitude, max_altitude]:
                lon, lat = rpc.localization(u, v, alt)

                x, y, z = latlon_to_ecef_custom(lat, lon, alt)
                boundary_points.append(np.stack([x, y, z], axis=-1))

    return np.array(boundary_points, dtype=np.float64)


def get_cam_center(col, row, rpc, alt=0.0):
    lons, lats = rpc.localization(col, row, alt)
    lla_coords = np.vstack([lons, lats, alt])
    return lla_coords


def compute_scene_origin(cam_centers):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    center, diagonal = get_center_and_diag(cam_centers)
    return center


def get_sun_position(sun_elevation_deg, sun_azimuth_deg, height):
    sun_el = np.radians(sun_elevation_deg)
    sun_az = np.radians(sun_azimuth_deg)

    sun_direction = np.array(
        [np.sin(sun_az) * np.cos(sun_el), np.cos(sun_az) * np.cos(sun_el), np.sin(sun_el)]
    )
    sun_position = sun_direction * height
    return sun_position


def find_duplicate_rows_and_calculate_group_mean(matrix):
    if matrix.size == 0:
        return matrix

    key_columns = matrix[:, :3]

    tolerance = 1e-6
    rounded_keys = np.round(key_columns / tolerance).astype(np.int64)

    hash_keys = (
        rounded_keys[:, 0].astype(np.int64) * 1000000000000
        + rounded_keys[:, 1].astype(np.int64) * 1000000
        + rounded_keys[:, 2].astype(np.int64)
    )

    sorted_indices = np.argsort(hash_keys)
    sorted_hash_keys = hash_keys[sorted_indices]

    unique_keys, start_indices = np.unique(sorted_hash_keys, return_index=True)

    end_indices = np.append(start_indices[1:], len(sorted_hash_keys))

    result_rows = []
    for start_idx, end_idx in zip(start_indices, end_indices):
        group_original_indices = sorted_indices[start_idx:end_idx]
        group_data = matrix[group_original_indices]
        group_mean = np.mean(group_data, axis=0)
        result_rows.append(group_mean)

    if result_rows:
        return np.vstack(result_rows)
    else:
        return matrix


def bilinear_interpolation(image, points):
    num_points = points.shape[0]
    num_channels = image.shape[2] if len(image.shape) > 2 else 1
    interpolated_colors = np.zeros((num_points, num_channels))

    height, width = image.shape[:2]

    for i, (x, y) in enumerate(points):
        x1, y1 = int(x), int(y)
        x2, y2 = min(x1 + 1, width - 1), min(y1 + 1, height - 1)

        alpha = x - x1
        beta = y - y1

        for c in range(num_channels):
            Q11 = image[y1, x1, c]
            Q12 = image[y2, x1, c]
            Q21 = image[y1, x2, c]
            Q22 = image[y2, x2, c]

            interpolated_colors[i, c] = (
                (1 - alpha) * (1 - beta) * Q11
                + alpha * (1 - beta) * Q21
                + (1 - alpha) * beta * Q12
                + alpha * beta * Q22
            )

    return interpolated_colors


def fit_at_distance(xyz, uv, centre, rz, distance):
    X = np.column_stack((xyz, np.ones(len(xyz))))
    target = uv - centre
    for k in range(5):
        denom = 1 + (xyz @ rz) / distance
        M = np.linalg.lstsq(X / denom[:, None], target, rcond=None)[0].T
        sy = np.linalg.norm(M[1, :3])
        ry = M[1, :3] / sy
        h = M[0, :3] @ ry
        rx = M[0, :3] - h * ry
        sx = np.linalg.norm(rx)
        rx = rx / sx
        rz = np.cross(rx, ry)
    R = np.stack([rx, ry, rz])
    ty = M[1, 3] / sy
    tx = (M[0, 3] - h * ty) / sx
    T = np.array([tx, ty, distance])
    A = distance * np.array([[sx, h], [0, sy]])
    return R, T, A


def calibrate_full_K(xyzs, uvs, width, height, image_shape):
    """Fit the focal lengths and skew while keeping the refined distance."""

    K0, R0, T0, _, _, _ = compute_camera_params(xyzs, uvs, width, height, image_shape)
    centre = K0[:2, 2]
    R, T, A = fit_at_distance(xyzs, uvs, centre, R0[2], T0[2])
    assert np.allclose(R @ R.T, np.eye(3), rtol=0, atol=1e-10)
    assert np.linalg.det(R) > 0.999999 and np.isfinite(A).all()
    K = K0.copy()
    K[:2, :2] = A
    projected = xyzs @ R.T + T
    assert np.min(projected[:, 2]) > 0
    diff = (projected[:, :2] / projected[:, 2:]) @ A.T + centre - uvs
    rms = np.sqrt(np.mean(np.sum(diff * diff, axis=1)))
    return K, R, T, focal2fov(A[0, 0], width), focal2fov(A[1, 1], height), rms
