import re
from pathlib import Path

from setuptools import setup

version_text = Path("nitro_python/__init__.py").read_text(encoding="utf-8")
version_match = re.search(
    r'^__version__\s*=\s*["\']([^"\']+)', version_text, re.MULTILINE
)
if version_match is None:
    raise RuntimeError("nitro_python/__init__.py does not define __version__")
version = version_match.group(1)

setup(
    name="nitro-python",
    version=version,
    description="Compiler for the Nitro programming language",
    long_description=Path("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    author="Arshavir Mirzakhani",
    author_email="mail@arshavirm.com",
    license="MIT",
    packages=["nitro_python"],
    package_data={"nitro_python": ["toolchains/*.toml", "cmake/*.cmake"]},
    python_requires=">=3.10",
    install_requires=[
        "llvmlite>=0.50.0",
        "colorama>=0.4.6",
        "tomli>=2.0; python_version < '3.11'",
    ],
    entry_points={
        "console_scripts": [
            "nitro=nitro_python.main:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
    ],
)
