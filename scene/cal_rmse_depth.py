import rasterio
import numpy as np
import os
from plyflatten.utils import rasterio_crs, crs_proj
from rasterio.enums import Resampling
from rasterio.warp import reproject
import dsmr
import iio


def _read_on_grid(path, profile, resampling=Resampling.bilinear, source_crs=None):
    """Resample the raster and leave uncovered cells as NaN."""
    data = np.full((profile["height"], profile["width"]), np.nan, dtype=np.float32)
    with rasterio.open(path) as src:
        # Read an array to override the embedded CRS.
        source = src.read(1) if source_crs is not None else rasterio.band(src, 1)
        reproject(
            source=source, destination=data,
            src_transform=src.transform, src_crs=source_crs or src.crs,
            src_nodata=src.nodata, dst_transform=profile["transform"],
            dst_crs=profile["crs"], dst_nodata=np.nan, resampling=resampling,
        )
    return data


def match_dsm_grid(in_path, reference_path, out_path, source_crs=None):
    """Resample to the reference grid. Use source_crs to override an incorrect CRS label."""
    if os.path.realpath(out_path) in (os.path.realpath(in_path), os.path.realpath(reference_path)):
        raise ValueError("Use a separate output path to preserve the input and reference DSMs")
    with rasterio.open(reference_path) as ref:
        profile = ref.profile.copy()
    profile.update(dtype="float32", count=1, nodata=np.nan)
    data = _read_on_grid(in_path, profile, source_crs=source_crs)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data, 1)


def ScaleDSM(dsm_in_path, zonestring, dsm_out_path, upscale_factor=1, dst_transform=None, Print=False):
    with rasterio.open(dsm_in_path, 'r') as dataset:
        newHei = int(dataset.height * upscale_factor)
        newWid = int(dataset.width * upscale_factor)
        if Print:
            print('newHei, newWid: ', newHei, newWid)
        data = dataset.read(
            out_shape=(
                dataset.count,
                newHei,
                newWid
            ),
            resampling=Resampling.bilinear
        )
        transform = dataset.transform * dataset.transform.scale(
            (1.0 / upscale_factor),
            (1.0 / upscale_factor)
        )
        if Print:
            print(transform)

        profile = dataset.profile

        crs_proj1 = rasterio_crs(crs_proj(zonestring, crs_type='UTM'))
        profile.update(transform=transform, height=newHei, width=newWid, crs=dataset.crs or crs_proj1)

        if dst_transform != None:
            profile.update(transform=dst_transform)

        with rasterio.open(dsm_out_path, 'w', **profile) as dst:
            dst.write(data)


def get_info(aoi_id):
    if aoi_id[0:3] == 'JAX':
        zonestring = "17R"
        resolution = 0.5
        upscale_factor = 1
    elif aoi_id[0:3] == 'Dji':
        zonestring = "38N"
        resolution = 2.5
        upscale_factor = 5
    elif aoi_id[0:3] == 'IAR':
        # plyflatten uses N or S for the hemisphere.
        zonestring = "21S"
        resolution = 0.3
        upscale_factor = 1
    elif aoi_id[0:3] == 'OMA':
        zonestring = "15T"
        resolution = 0.5
        upscale_factor = 1

    return zonestring, resolution, upscale_factor


def get_dsm_from_dense_depth(cloud, zonestring, dsm_out_path, resolution, roi_txt=None, dst_transform=None,
                             reference_dsm_path=None):
    reference_profile = None
    if reference_dsm_path is not None:
        if roi_txt is not None or dst_transform is not None:
            raise ValueError("A reference DSM grid cannot be combined with another ROI/transform")
        with rasterio.open(reference_dsm_path) as ref:
            reference_profile = ref.profile.copy()
        t = reference_profile["transform"]
        cloud_crs = rasterio_crs(crs_proj(zonestring, crs_type="UTM"))
        if reference_profile["crs"] != cloud_crs:
            raise ValueError("Reference DSM CRS must match the UTM point cloud")
        if t.a <= 0 or t.e >= 0 or t.b != 0 or t.d != 0 or not np.isclose(t.a, -t.e):
            raise ValueError("DSM rasterization requires a north-up grid with square pixels")
        xoff, yoff = t.c, t.f
        xsize, ysize = reference_profile["width"], reference_profile["height"]
        resolution = t.a
    elif roi_txt is not None:
        gt_roi_metadata = np.loadtxt(roi_txt)
        xoff, yoff = gt_roi_metadata[0], gt_roi_metadata[1]
        xsize, ysize = int(gt_roi_metadata[2]), int(gt_roi_metadata[2])
        resolution = gt_roi_metadata[3]
        yoff += ysize * resolution  # weird but seems necessary ?
    else:
        xmin, xmax = cloud[:, 0].min(), cloud[:, 0].max()
        ymin, ymax = cloud[:, 1].min(), cloud[:, 1].max()
        xoff = np.floor(xmin / resolution) * resolution
        xsize = int(1 + np.floor((xmax - xoff) / resolution))
        yoff = np.ceil(ymax / resolution) * resolution
        ysize = int(1 - np.floor((ymin - yoff) / resolution))

    from plyflatten import plyflatten
    import affine

    dsm = plyflatten(cloud, xoff, yoff, resolution, xsize, ysize, radius=1, sigma=float("inf"))

    output_crs = rasterio_crs(crs_proj(zonestring, crs_type="UTM"))

    if dsm_out_path is not None:
        profile = {}
        profile["dtype"] = dsm.dtype
        profile["height"] = dsm.shape[0]
        profile["width"] = dsm.shape[1]
        profile["count"] = 1
        profile["driver"] = "GTiff"
        profile["nodata"] = float("nan")
        profile["crs"] = output_crs
        if reference_profile is not None:
            profile["transform"] = reference_profile["transform"]
            profile["crs"] = reference_profile["crs"]
        elif dst_transform != None:
            profile["transform"] = dst_transform
        else:
            profile["transform"] = affine.Affine(resolution, 0.0, xoff, 0.0, -resolution, yoff)
        dsm_out_path=dsm_out_path+"/render.tif"
        with rasterio.open(dsm_out_path, "w", **profile) as f:
            f.write(dsm[:, :, 0], 1)


def compute_mae(pred_dsm_path: str, gt_dir: str, aoi_id: str, enable_vis_mask: bool = True, filter_tree: bool = True):
    gt_dsm_path = os.path.join(gt_dir, "{}_DSM.tif".format(aoi_id))

    if os.path.exists(os.path.join(gt_dir, "{}_CLS_v2.tif".format(aoi_id))):
        gt_seg_path = os.path.join(gt_dir, "{}_CLS_v2.tif".format(aoi_id))
    else:
        gt_seg_path = os.path.join(gt_dir, "{}_CLS.tif".format(aoi_id))

    assert os.path.exists(gt_dsm_path), f"{gt_dsm_path} not found"
    assert os.path.exists(gt_seg_path), f"{gt_seg_path} not found"

    if os.path.exists(os.path.join(gt_dir, "{}_DSM.txt".format(aoi_id))):
        gt_roi_path = os.path.join(gt_dir, "{}_DSM.txt".format(aoi_id))
        gt_roi_metadata = np.loadtxt(gt_roi_path)
    else:
        # Use the full reference grid.
        gt_roi_metadata = None

    if enable_vis_mask:
        vis_mask_path = os.path.join(os.path.dirname(__file__), f"vis_masks/{aoi_id}.tif".format(aoi_id))
        if not os.path.exists(vis_mask_path):
            vis_mask_path = None
    else:
        vis_mask_path = None

    if filter_tree:
        tree_mask_path = os.path.join(os.path.dirname(__file__), f"tree_masks/{aoi_id}.png".format(aoi_id))
        if not os.path.exists(tree_mask_path):
            tree_mask_path = None
    else:
        tree_mask_path = None

    diff, rdsm, profile = dsm_pointwise_diff(pred_dsm_path, gt_dsm_path, gt_roi_metadata, water_mask_path=gt_seg_path, vis_mask_path=vis_mask_path, tree_mask_path=tree_mask_path)

    mae = np.nanmean(abs(diff.ravel()))
    return mae, diff, rdsm, profile


def dsm_pointwise_diff(in_dsm_path: str, gt_dsm_path: str, dsm_metadata, water_mask_path = None, vis_mask_path = None, tree_mask_path = None):
    """Align the predicted DSM and return signed height errors on the reference grid."""
    with rasterio.open(gt_dsm_path, "r") as f:
        gt_dsm = f.read()[0, :, :]
        gt_profile = f.profile.copy()

    if dsm_metadata is None:
        profile = gt_profile
    else:
        # Legacy datasets store their square ROI separately from the TIFF.
        xoff, yoff, size, resolution = dsm_metadata
        size = int(size)
        with rasterio.open(in_dsm_path) as src:
            profile = src.profile.copy()
        profile.update(width=size, height=size, transform=rasterio.transform.from_origin(
            xoff, yoff + size * resolution, resolution, resolution))
    profile.update(dtype="float32", count=1, nodata=np.nan)
    pred_dsm = _read_on_grid(in_dsm_path, profile)

    if water_mask_path is not None:
        if dsm_metadata is None:
            mask = _read_on_grid(water_mask_path, profile, Resampling.nearest)
        else:
            with rasterio.open(water_mask_path, "r") as f:
                mask = f.read()[0, :, :]
        water_mask = mask == 9
        if ("CLS.tif" in water_mask_path) and (os.path.exists(water_mask_path.replace("CLS.tif", "WATER.png"))):
            mask = iio.read(water_mask_path.replace("CLS.tif", "WATER.png"))[..., 0]
            water_mask = mask == 0

        water_mask = water_mask[:pred_dsm.shape[0], :pred_dsm.shape[1]]
        pred_dsm[water_mask] = np.nan

    if vis_mask_path is not None:
        vis_mask = rasterio.open(vis_mask_path).read()[0,...] > 0.5
        pred_dsm[vis_mask] = np.nan

    if tree_mask_path is not None:
        tree_mask = rasterio.open(tree_mask_path).read()[0,...] < 0.5
        tree_mask = tree_mask[:pred_dsm.shape[0], :pred_dsm.shape[1]]
        pred_dsm[np.logical_not(tree_mask)] = np.nan

    transform = dsmr.compute_shift(gt_dsm, pred_dsm, scaling=False)
    pred_rdsm = dsmr.apply_shift(pred_dsm, *transform)

    h = min(pred_rdsm.shape[0], gt_dsm.shape[0])
    w = min(pred_rdsm.shape[1], gt_dsm.shape[1])
    max_gt_alt = gt_dsm.max()
    min_gt_alt = gt_dsm.min()
    pred_rdsm = np.clip(pred_rdsm, min_gt_alt - 10, max_gt_alt + 10)
    err = pred_rdsm[:h, :w] - gt_dsm[:h, :w]

    return err, pred_rdsm, profile
