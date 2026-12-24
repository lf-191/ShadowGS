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

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="simple-knn",
    version="1.0.0",
    packages=["simple_knn"],
    ext_modules=[
        CUDAExtension(
            "simple_knn._C",
            ["spatial.cu", "simple_knn.cu", "ext.cpp"],
            extra_compile_args={"cxx": ["-O3", "-g0"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
    install_requires=["torch"],
)
