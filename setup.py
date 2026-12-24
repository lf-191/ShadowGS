"""Install the three CUDA packages from this source tree."""
from pathlib import Path

from setuptools import setup

ROOT = Path(__file__).resolve().parent
modules = ROOT / "submodules"
dependencies = (ROOT / "requirements.txt").read_text().splitlines()

setup(
    name="shadowgs-extensions",
    version="1.0.0",
    packages=[],
    install_requires=[
        *dependencies,
        f"simple-knn @ {(modules / 'simple-knn').as_uri()}",
        f"ShadowGS @ {(modules / 'diff-gaussian-rasterization_nor').as_uri()}",
        f"gtracer @ {(modules / 'gtracer').as_uri()}",
    ],
)
