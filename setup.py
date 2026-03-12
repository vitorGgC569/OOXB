import os
import subprocess
import sys
from setuptools import setup, Extension, find_packages
from setuptools.command.build_ext import build_ext

class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=''):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)

class CMakeBuild(build_ext):
    def build_extension(self, ext):
        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))

        if not os.path.exists(extdir):
            os.makedirs(extdir)

        # Debug configuration
        debug = int(os.environ.get("DEBUG", 0)) if self.debug is None else self.debug
        cfg = "Debug" if debug else "Release"

        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            f"-DCMAKE_BUILD_TYPE={cfg}",
        ]

        build_args = []
        if "CMAKE_BUILD_PARALLEL_LEVEL" not in os.environ:
             build_args += ["-j2"]

        if not os.path.exists(self.build_temp):
            os.makedirs(self.build_temp)

        print(f"Building CMake extension: {ext.name}")
        print(f"Source Dir: {ext.sourcedir}")
        print(f"Build Temp: {self.build_temp}")
        print(f"Output Dir: {extdir}")

        subprocess.check_call(["cmake", ext.sourcedir] + cmake_args, cwd=self.build_temp)
        subprocess.check_call(["cmake", "--build", "."] + build_args, cwd=self.build_temp)

setup(
    name="oxtacore",
    version="3.1.0",
    description="High Performance LLM Data Ingestion Library (Hybrid Python/C++)",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    author="OxtaCore Team",
    url="https://github.com/oxtacore/oxtacore", # Placeholder
    packages=find_packages(exclude=["tests", "benchmarks", "examples", "prototypes"]),
    ext_modules=[CMakeExtension("aion_core", sourcedir="aion_core_cpp")],
    cmdclass={"build_ext": CMakeBuild},
    install_requires=[
        "numpy",
        "torch",
        "tiktoken",
        "numba",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: C++",
        "License :: OSI Approved :: MIT License",
        "Operating System :: POSIX :: Linux",
        "Operating System :: Microsoft :: Windows",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
)
