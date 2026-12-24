"""Render saved models and measure test PSNR and DSM MAE."""

import argparse
import csv
import fcntl
import os
from pathlib import Path
from statistics import mean

os.environ.setdefault("GDAL_PAM_ENABLED", "NO")

import torch

from arguments import ModelParams, PipelineParams
from scene import GaussianModel, Scene
from scene.derect_light_sh import DirectLightEnv
from train import dsm_report, training_report


@torch.no_grad()
def evaluate(source, model, dest):
    parser = argparse.ArgumentParser()
    params = ModelParams(parser)
    pipeline = PipelineParams(parser)
    args = parser.parse_args(["-s", str(source), "-m", str(model), "--eval"])
    dataset = params.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
    step = scene.loaded_iter
    light = DirectLightEnv(dataset.global_shs_degree)
    checkpoint = model / f"Sky_light/iteration_{step}/env_light_chkpnt{step}.pth"
    if light.create_from_ckpt(checkpoint) != step:
        raise ValueError(f"Lighting and Gaussian checkpoints differ for {source.name}")
    gaussians.build_bvh()
    background = torch.zeros(3, device="cuda")
    render_args = (
        scene,
        step,
        pipeline.extract(args),
        background,
        dataset.kernel_size,
        {"env_light": light},
        dest,
    )
    rgb = training_report(*render_args)
    dsm = dsm_report(source.name, dataset, *render_args)
    return [source.name, step, rgb["count"], dsm["mae"], rgb["psnr"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--data", type=Path, default=Path("data"))
    parser.add_argument("-m", "--output", type=Path, default=Path("output"))
    parser.add_argument("--aoi", nargs="+", help="Evaluate only these areas")
    args = parser.parse_args()
    areas = args.aoi or sorted(p.parent.name for p in args.output.glob("*/point_cloud") if p.is_dir())
    if not areas:
        parser.error(f"No trained models in {args.output}")
    if any(Path(a).name != a or a in (".", "..") for a in areas) or len(set(areas)) != len(areas):
        parser.error("Use distinct AOI names")
    dest = args.output / "eval"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    with (args.output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This output directory is busy.")
        for area in areas:
            rows.append(evaluate(args.data / area, args.output / area, dest / area))
            torch.cuda.empty_cache()
        rows.append(["Mean", "", "", mean(r[3] for r in rows), mean(r[4] for r in rows)])
        name = "metrics.csv" if not args.aoi else "metrics_" + "_".join(areas) + ".csv"
        with (dest / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["AOI", "iterations", "test_views", "MAE_m", "PSNR_dB"])
            writer.writerows(rows)
    print(f"MAE {rows[-1][3]:.4f} m | PSNR {rows[-1][4]:.3f} dB | {dest / name}")


if __name__ == "__main__":
    main()
