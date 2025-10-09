"""
Setup script for customized_qat package.

Supports both pure Python and CPython extension builds.
"""

from setuptools import setup, find_packages, Extension
from setuptools.command.build_ext import build_ext
import sys
import os


# Read version from package
def read_version():
    version_file = os.path.join('customized_qat', '__init__.py')
    with open(version_file, 'r') as f:
        for line in f:
            if line.startswith('__version__'):
                return line.split('=')[1].strip().strip('"').strip("'")
    return '0.1.0'


# Read README for long description
def read_readme():
    readme_file = 'README.md'
    if os.path.exists(readme_file):
        with open(readme_file, 'r', encoding='utf-8') as f:
            return f.read()
    return ''


# Read requirements
def read_requirements():
    req_file = 'requirements.txt'
    if os.path.exists(req_file):
        with open(req_file, 'r') as f:
            return [line.strip() for line in f if line.strip() and not line.startswith('#')]
    return []


# Optional C++ extensions for performance-critical operations
# Set environment variable BUILD_CPYTHON=1 to enable C++ extensions
BUILD_CPYTHON = os.environ.get('BUILD_CPYTHON', '0') == '1'


class BuildExt(build_ext):
    """Custom build extension to handle optional C++ builds."""

    def build_extensions(self):
        if not BUILD_CPYTHON:
            print("Skipping C++ extensions. Set BUILD_CPYTHON=1 to enable.")
            return

        # Try to build C++ extensions
        try:
            super().build_extensions()
        except Exception as e:
            print(f"Warning: Failed to build C++ extensions: {e}")
            print("Falling back to pure Python implementation.")


# C++ extensions (optional)
ext_modules = []
if BUILD_CPYTHON:
    # Example: quantization kernels in C++
    ext_modules.append(
        Extension(
            'customized_qat._quantize_kernels',
            sources=['csrc/quantize_kernels.cpp'],
            include_dirs=[],
            extra_compile_args=['-std=c++14', '-O3'],
        )
    )


setup(
    name='customized_qat',
    version=read_version(),
    author='Your Name',
    author_email='your.email@example.com',
    description='Customized Quantization Aware Training API for PyTorch',
    long_description=read_readme(),
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/customized_qat',
    packages=find_packages(exclude=['tests', 'examples', 'docs']),
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Software Development :: Libraries :: Python Modules',
    ],
    python_requires='>=3.8',
    install_requires=read_requirements(),
    extras_require={
        'dev': [
            'pytest>=7.0.0',
            'pytest-cov>=3.0.0',
            'black>=22.0.0',
            'flake8>=4.0.0',
            'mypy>=0.950',
            'jupyter>=1.0.0',
            'notebook>=6.4.0',
        ],
        'examples': [
            'matplotlib>=3.5.0',
            'tensorboard>=2.10.0',
        ],
    },
    ext_modules=ext_modules,
    cmdclass={'build_ext': BuildExt},
    include_package_data=True,
    zip_safe=False,
    entry_points={
        'console_scripts': [
            'customized-qat=customized_qat.cli:main',
        ],
    },
)
