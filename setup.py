"""
setup.py — compiles the optional C++ extension _image_stats.

The extension accelerates per-pixel brightness computation (see
src/cleanvision/utils/_image_stats.cpp). If compilation fails the package
still works; image_property.py falls back to the pure-numpy path.

Build:
    pip install -e .          # compiles the extension in-place
    pip install -e . --no-build-isolation  # if pybind11 already installed
"""

from setuptools import Extension, setup

try:
    import pybind11

    ext = Extension(
        name="cleanvision.utils._image_stats",
        sources=["src/cleanvision/utils/_image_stats.cpp"],
        include_dirs=[pybind11.get_include()],
        extra_compile_args=[
            "-O3",
            "-march=native",   # use host CPU's SIMD (AVX2 / SSE4 etc.)
            "-ffast-math",     # allow FP shortcuts; safe for brightness ∈ [0,1]
            "-std=c++14",
        ],
        language="c++",
    )
    ext_modules = [ext]
except ImportError:
    ext_modules = []

setup(ext_modules=ext_modules)
