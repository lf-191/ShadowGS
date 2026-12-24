# Third-party notices

ShadowGS builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [RaDe-GS](https://github.com/HKUST-SAIL/RaDe-GS). The [Gaussian-Splatting License](submodules/diff-gaussian-rasterization_nor/LICENSE.md) limits use of the covered work and its derivatives to non-commercial research and evaluation. The following notices apply to the respective third-party components.

## Utilities

| Component and attribution | Use in ShadowGS | License |
| --- | --- | --- |
| [pytorch-ssim](https://github.com/Po-Hsun-Su/pytorch-ssim), copyright 2017 Evan Su | SSIM and Gaussian windows in [loss_utils.py](utils/loss_utils.py) | [MIT](third_party/licenses/pytorch-ssim-MIT.txt) |
| [Plenoxels](https://github.com/sxyu/svox2), copyright 2021 the Plenoxels authors | `get_expon_lr_func` in [general_utils.py](utils/general_utils.py) | [BSD 2-Clause](third_party/licenses/Plenoxels-BSD-2-Clause.txt) |
| [JaxNeRF](https://github.com/google-research/google-research/tree/master/jaxnerf), The Google Research Authors | The Plenoxels learning rate schedule adapts the [JaxNeRF decay function](https://github.com/google-research/google-research/blob/master/jaxnerf/nerf/utils.py) to NumPy | [Apache 2.0](third_party/licenses/JaxNeRF-Apache-2.0.txt) |
| [Sat-NeRF](https://github.com/centreborelli/satnerf), copyright 2022 rogermm14, gfacciol, tehret | Satellite metadata and RPC utilities in [sat_utils.py](utils/sat_utils.py) and DSM registration in [dsmr.py](dsmr.py) | [BSD 3-Clause](third_party/licenses/Sat-NeRF-BSD-3-Clause.txt) |
| PlenOctree, copyright 2021 The PlenOctree Authors | Spherical harmonics | [BSD notice in sh_utils.py](utils/sh_utils.py) |

## Rendering and dependencies

- The [rasterizer](submodules/diff-gaussian-rasterization_nor/LICENSE.md) and [simple-knn](submodules/simple-knn/LICENSE.md) retain their Gaussian-Splatting licenses.
- The 3D filter in [gaussian_model.py](scene/gaussian_model.py) follows the [Mip-Splatting](https://github.com/autonomousvision/mip-splatting) filtering strategy used in RaDe-GS.
- [Gaussian Opacity Fields](https://github.com/autonomousvision/gaussian-opacity-fields) contributed the densification strategy and routines for marching tetrahedra. Its [license](https://github.com/autonomousvision/gaussian-opacity-fields/blob/main/LICENSE.md) is the Gaussian-Splatting License.
- [gtracer](https://github.com/LogosIntelligenceLab/gtracer/tree/91ad73289ad44ae5233592e35bd5af985b285324) includes components covered by the [kiui MIT license](submodules/gtracer/LICENSE_KIUI) and the [NVIDIA source code license for instant neural graphics primitives](submodules/gtracer/LICENSE_NVIDIA). The [GPU memory header](submodules/gtracer/include/gtracer/gpu_memory.h) carries its own BSD notice.
- [GLM](third_party/glm/copying.txt) is available under the Happy Bunny License or the MIT License.
- [OptiX 7.5.0](https://github.com/NVIDIA/optix-dev/tree/4bcbb37d69476e3be620c1453b4ea729fb5e8f7a) is provided by NVIDIA through a Git submodule. See the [NVIDIA license](https://github.com/NVIDIA/optix-dev/blob/4bcbb37d69476e3be620c1453b4ea729fb5e8f7a/LICENSE.txt) and [per-header license information](https://github.com/NVIDIA/optix-dev/blob/4bcbb37d69476e3be620c1453b4ea729fb5e8f7a/license_info.txt).

## Additional credits

The DSM registration code also draws on [EOGS](https://github.com/mezzelfo/EOGS/blob/master/scripts/eval/dsmr.py). The depth and normal helpers in [graphics_utils.py](utils/graphics_utils.py) were adapted from `hugoycj/2dgs-gaustudio`. The original coordinate conversion code in [geo.py](geo.py) credits wuzida.
