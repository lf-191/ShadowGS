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

from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

THIRD_PARTY = Path(__file__).resolve().parents[2] / "third_party"

setup(
    name="ShadowGS",
    version="1.0.0",
    packages=["ShadowGS"],
    ext_modules=[
        CUDAExtension(
            "ShadowGS._C",
            [
                "cuda_rasterizer/rasterizer_impl.cu",
                "cuda_rasterizer/forward.cu",
                "cuda_rasterizer/backward.cu",
                "rasterize_points.cu",
                "ext.cpp",
            ],
            include_dirs=[str(THIRD_PARTY)],
            extra_compile_args={
                "cxx": ["-O3", "-g0"],
                "nvcc": ["-O3", "--expt-extended-lambda", "--expt-relaxed-constexpr"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
    install_requires=["torch"],
)
