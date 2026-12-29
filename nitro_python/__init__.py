__version__ = "0.10.0"
__author__ = "Arshavir Mirzakhani"

from .api import Compiler, CompilerOptions
from .Codegen import (
    CodeGenerator,
    CodegenError,
    compile_module,
    compile_programs,
    compile_source,
    compile_sources,
    generate_module,
    verify_module,
)

__all__ = [
    "CodegenError",
    "CodeGenerator",
    "Compiler",
    "CompilerOptions",
    "__author__",
    "__version__",
    "compile_module",
    "compile_programs",
    "compile_source",
    "compile_sources",
    "generate_module",
    "verify_module",
]
