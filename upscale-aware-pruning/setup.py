"""Setup script for UPSCALE-Aware Pruning."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="upscale-aware-pruning",
    version="0.1.0",
    author="Research Team",
    author_email="research@example.com",
    description="Differentiable structure-aware pruning for UPSCALE framework",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/research/upscale-aware-pruning",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "mypy>=1.5.0",
            "flake8>=6.1.0",
            "black>=23.9.0",
        ],
        "docs": [
            "sphinx>=7.2.0",
            "sphinx-rtd-theme>=1.3.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "upscale-aware-train=upscale_aware.cli:train",
            "upscale-aware-prune=upscale_aware.cli:prune",
            "upscale-aware-evaluate=upscale_aware.cli:evaluate",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)