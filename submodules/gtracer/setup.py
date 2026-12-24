from pathlib import Path
import subprocess

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

ROOT = Path(__file__).resolve().parent
THIRD_PARTY = ROOT.parents[1] / "third_party"


class OptixBuild(BuildExtension):
    """Embed the OptiX programs before compiling the tracer."""

    def build_extensions(self):
        if not CUDA_HOME:
            raise RuntimeError("Set CUDA_HOME to the CUDA Toolkit directory.")
        tools = Path(CUDA_HOME) / "bin"
        build = Path(self.build_temp).resolve()
        build.mkdir(parents=True, exist_ok=True)
        with (build / "optix_ptx.h").open("wb") as header:
            for source in sorted((ROOT / "src/optix").glob("gaussiantrace*.cu")):
                ptx = build / (source.stem + ".ptx")
                subprocess.run([
                    tools / "nvcc", "--ptx", "-std=c++17", "-O3", "-arch=compute_75",
                    "-DTCNN_MIN_GPU_ARCH=0", "--expt-relaxed-constexpr",
                    f"-I{ROOT / 'include'}", f"-I{THIRD_PARTY}", f"-I{THIRD_PARTY / 'optix'}",
                    source, "-o", ptx,
                ], check=True)
                subprocess.run([
                    tools / "bin2c", "--name", source.stem + "_ptx", ptx,
                ], stdout=header, check=True)
        for extension in self.extensions:
            extension.include_dirs.append(str(build))
        super().build_extensions()


setup(
    name="gtracer",
    version="0.1.0",
    author="Chun Gu",
    description="3D Gaussian RayTracer",
    packages=["gtracer"],
    ext_modules=[
        CUDAExtension(
            "gtracer._C",
            ["src/bvh.cu", "src/bindings.cu"],
            include_dirs=[str(ROOT / "include"), str(THIRD_PARTY), str(THIRD_PARTY / "optix")],
            extra_compile_args={
                "cxx": ["-O3", "-g0"],
                "nvcc": [
                    "-O3", "--expt-extended-lambda", "--expt-relaxed-constexpr",
                    "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "-U__CUDA_NO_HALF2_OPERATORS__",
                ],
            },
        )
    ],
    cmdclass={"build_ext": OptixBuild.with_options(use_ninja=False)},
    install_requires=["torch"],
)
