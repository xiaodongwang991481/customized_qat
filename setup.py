from __future__ import annotations

import os
from pathlib import Path

from setuptools import Extension, find_packages, setup

PACKAGE_NAME = "customized-qat"
MODULE_NAME = "customized_qat"
VERSION = "0.1.0"
BASE_DIR = Path(__file__).parent


def read_long_description() -> str:
    readme = BASE_DIR / "README.md"
    return readme.read_text(encoding="utf-8") if readme.exists() else ""


def choose_extensions():
    user_flag = os.environ.get("CUSTOMIZED_QAT_BUILD_EXT", "").strip().lower()
    if user_flag in {"0", "false", "no", "off"}:
        return []

    try:
        from Cython.Build import cythonize
    except ImportError as exc:
        if user_flag in {"1", "true", "yes", "on"}:
            raise RuntimeError(
                "Cython is required when CUSTOMIZED_QAT_BUILD_EXT is set."
            ) from exc
        return []

    module_names = ["api", "constraints"]
    extensions = [
        Extension(
            f"{MODULE_NAME}.{module}",
            [f"{MODULE_NAME}/{module}.py"],
        )
        for module in module_names
    ]
    return cythonize(
        extensions,
        compiler_directives={"language_level": "3"},
    )


setup(
    name=PACKAGE_NAME,
    version=VERSION,
    description="Utilities for quantization-aware training with constraint enforcement.",
    long_description=read_long_description(),
    long_description_content_type="text/markdown",
    author="",
    url="https://github.com/xiaodongwang991481/customized_qat",
    packages=find_packages(exclude=("examples", "tests", "tests.*")),
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.13",
        "torchvision>=0.14",
    ],
    extras_require={
        "jupyter": [
            "jupyterlab>=3.0",
            "ipykernel>=6.0",
            "nbformat>=5.0",
        ],
        "dev": [
            "cython>=0.29",
            "pytest",
            "jupyterlab>=3.0",
            "ipykernel>=6.0",
            "nbformat>=5.0",
        ],
    },
    include_package_data=True,
    zip_safe=False,
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Software Development :: Libraries",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    ext_modules=choose_extensions(),
)
