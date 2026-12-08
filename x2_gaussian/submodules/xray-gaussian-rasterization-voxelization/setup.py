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
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

_root = os.path.dirname(os.path.abspath(__file__))
_glm_include = os.path.join(_root, "third_party/glm/")

# Target SMs for extension kernels (PyTorch wheel must also support your GPU, e.g. sm_120 for RTX 5090).
_nvcc_flags = [
    "-O3",
    "-gencode",
    "arch=compute_80,code=sm_80",
    "-gencode",
    "arch=compute_90,code=sm_90",
    "-gencode",
    "arch=compute_120,code=sm_120",
    "-I" + _glm_include,
]

setup(
    name="xray_gaussian_rasterization_voxelization",
    packages=["xray_gaussian_rasterization_voxelization"],
    ext_modules=[
        CUDAExtension(
            name="xray_gaussian_rasterization_voxelization._C",
            sources=[
                "cuda_rasterizer/rasterizer_impl.cu",
                "cuda_rasterizer/forward.cu",
                "cuda_rasterizer/backward.cu",
                "rasterize_points.cu",
                "cuda_voxelizer/voxelizer_impl.cu",
                "cuda_voxelizer/forward.cu",
                "cuda_voxelizer/backward.cu",
                "voxelize_points.cu",
                "ext.cpp",
            ],
            extra_compile_args={"nvcc": _nvcc_flags},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
