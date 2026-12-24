# ShadowGS

Shadow-Aware 3D Gaussian Splatting for Satellite Imagery

## Installation

Run the commands from the project root. Use Linux with a C++17 compiler, an NVIDIA driver with OptiX support, and a CUDA Toolkit that provides `nvcc` and `bin2c`. Install the development libraries for PNG, JPEG, TIFF and WebP.

### Clone the repository

```bash
git clone --recurse-submodules https://github.com/lf-191/ShadowGS.git
cd ShadowGS
```

The [NVIDIA OptiX headers](https://github.com/NVIDIA/optix-dev/tree/v7.5.0) are pinned to version 7.5.0. If you already cloned ShadowGS without submodules, run `git submodule update --init --recursive` from the project root.

### Create an environment

Create a fresh environment for this source tree. Install the bundled CUDA extensions in that environment.

```bash
conda create -n shadowgs python=3.10 -y
conda activate shadowgs
```

### Install [PyTorch](https://pytorch.org/get-started/locally/) and dependencies

The following commands target CUDA 11.8. If the toolkit is installed elsewhere, set `CUDA_HOME` to its installation directory. Check that `nvcc --version` matches the CUDA version of PyTorch.

```bash
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

### Install submodules

The three CUDA extensions are included under `submodules/`. Install them after PyTorch so each extension can compile against the active environment.

| Submodule | Purpose |
| --- | --- |
| `diff-gaussian-rasterization_nor` | Rasterizes Gaussians to produce color, depth and normal maps. |
| `simple-knn` | Computes nearest-neighbor distances for the initial Gaussian scales. |
| `gtracer` | Traces solar visibility using NVIDIA OptiX. |

```bash
python -m pip install submodules/diff-gaussian-rasterization_nor --no-build-isolation
python -m pip install submodules/simple-knn --no-build-isolation
python -m pip install submodules/gtracer --no-build-isolation
```

Check the installation on a machine with an NVIDIA GPU.

```bash
python -m pip check
python -c "import torch, ShadowGS._C, simple_knn._C, gtracer._C; print(torch.cuda.get_device_name(0))"
```

## Data

Extract the [dataset](https://drive.google.com/drive/folders/14v18LyR4TpMmkS4JzYb3qZOizY7GILK1?hl=zh-cn) under `data/`. Keep the original filenames and splits.

```text
ShadowGS/
├── data/
│   ├── JAX_004/
│   │   ├── crops_rpcs_ba/   # RPC JSON files, pts3d.npy, train.txt, test.txt
│   │   ├── RGB-crops/       # RGB GeoTIFFs
│   │   └── Truth/           # DSM, class map and optional DSM.txt
│   ├── JAX_068/
│   └── ...
└── process_camra/
```

## Training

```bash
bash run.sh
```

The script prepares the data and calls `train.py` for each area. It trains JAX and OMA for 5,000 iterations and IARPA for 10,000. Models are saved in `output/<AOI>/`.

The script reuses the five preprocessing files for each area when all are present. If you change the input images, RPCs or splits, use a fresh data directory.

## Evaluation

```bash
python eval.py
```

This reloads the saved models and writes the test RGB images, DSM and height errors to `output/eval/<AOI>/`. See `output/eval/metrics.csv` for height MAE (m) and test PSNR (dB).

## Quick installation test

To check a new installation before training all ten areas, use a fresh copy of JAX_004. The first command prepares the input files for training. The short run checks training, saving and reloading. Use the full training schedule above for accuracy measurements.

```bash
python process_camra/RPC_to_camera.py --root_dir data/JAX_004 --scale 1
python train.py -s data/JAX_004 -m output/check/JAX_004 --aoi_id JAX_004 --eval --iterations 12 --seed 0
python eval.py -s data -m output/check --aoi JAX_004
```

## Acknowledgments

We thank the authors of the following projects for making their code publicly available.

1. [RaDe-GS](https://github.com/HKUST-SAIL/RaDe-GS) for depth and normal rasterization in Gaussian splatting.
2. [3D Gaussian Ray Tracer (gtracer)](https://github.com/LogosIntelligenceLab/gtracer/tree/91ad73289ad44ae5233592e35bd5af985b285324) for its unofficial implementation of 3D Gaussian Ray Tracing (3DGRT), which we use to trace solar visibility.
3. [EOGS](https://github.com/mezzelfo/EOGS) for its satellite image photogrammetry pipeline.
4. [Relightable 3D Gaussian](https://github.com/NJU-3DV/Relightable3DGaussian) for its approach to modeling illumination and visibility with Gaussian primitives.

<details>
<summary>BibTeX references for these repositories</summary>

```bibtex
@misc{zhang2024radegs,
    title = {{RaDe-GS}: Rasterizing Depth in Gaussian Splatting},
    author = {Zhang, Baowen and Fang, Chuan and Shrestha, Rakesh and Liang, Yixun and Long, Xiaoxiao and Tan, Ping},
    howpublished = {\url{https://github.com/HKUST-SAIL/RaDe-GS}},
    year = {2024}
}

@misc{gu2024gtracer,
    title = {3D Gaussian Ray Tracer},
    author = {Gu, Chun and Zhang, Li},
    howpublished = {\url{https://github.com/fudan-zvg/gtracer}},
    year = {2024}
}

@misc{savantaira2025eogs,
    title = {{EOGS}: Gaussian Splatting for Efficient Satellite Image Photogrammetry},
    author = {Savant Aira, Luca and Facciolo, Gabriele and Ehret, Thibaud},
    howpublished = {\url{https://github.com/mezzelfo/EOGS}},
    year = {2025}
}

@misc{gao2023relightable3dgaussian,
    title = {Relightable {3D} Gaussian: Real-time Point Cloud Relighting with {BRDF} Decomposition and Ray Tracing},
    author = {Gao, Jian and Gu, Chun and Lin, Youtian and Zhu, Hao and Cao, Xun and Zhang, Li and Yao, Yao},
    howpublished = {\url{https://github.com/NJU-3DV/Relightable3DGaussian}},
    year = {2023}
}
```

</details>

## Citation

If you use ShadowGS in your research, please cite our [GitHub repository](https://github.com/lf-191/ShadowGS).

```bibtex
@misc{luo2026shadowgs,
    title = {{ShadowGS}: Shadow-Aware {3D} Gaussian Splatting for Satellite Imagery},
    author = {Luo, Feng and Pan, Hongbo and Yang, Xiang and Jiang, Baoyu and Liu, Fengqing and Huang, Tao},
    howpublished = {\url{https://github.com/lf-191/ShadowGS}},
    year = {2026}
}
```
