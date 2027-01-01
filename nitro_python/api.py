"""Reusable facade for compiling Nitro source from Python."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

from llvmlite import ir

from . import Codegen
from .AST import Program


@dataclass(frozen=True)
class CompilerOptions:
    """Defaults shared by operations performed by a :class:`Compiler`."""

    module_name: str = "nitro_program"
    target_triple: str | None = None
    env: Mapping[str, tuple[str, str] | str] = field(default_factory=dict)
    warning_handler: Callable[[str], None] | None = None


class Compiler:
    """Compile Nitro text or parsed programs while reusing compiler options.

    Existing module-level helpers remain available for one-shot compilation.
    """

    def __init__(self, options: CompilerOptions | None = None) -> None:
        self.options = options or CompilerOptions()

    def compile_source(
        self,
        source: str,
        *,
        module_name: str | None = None,
        entry_name: str | None = None,
        library_mode: bool = False,
    ) -> ir.Module:
        effective_module_name = module_name or self.options.module_name
        return Codegen.compile_sources(
            {effective_module_name: source},
            module_name=effective_module_name,
            entry_name=entry_name,
            library_mode=library_mode,
            target_triple=self.options.target_triple,
            env=self.options.env,
            warning_handler=self.options.warning_handler,
        )

    def compile_sources(
        self,
        sources: Mapping[str, str],
        *,
        entry_name: str | None = None,
        library_mode: bool = False,
    ) -> ir.Module:
        return Codegen.compile_sources(
            dict(sources),
            module_name=self.options.module_name,
            entry_name=entry_name,
            library_mode=library_mode,
            target_triple=self.options.target_triple,
            env=self.options.env,
            warning_handler=self.options.warning_handler,
        )

    def compile_programs(
        self,
        programs: Mapping[str, Program],
        *,
        entry_name: str | None = None,
        library_mode: bool = False,
    ) -> ir.Module:
        return Codegen.compile_programs(
            dict(programs),
            module_name=self.options.module_name,
            entry_name=entry_name,
            library_mode=library_mode,
            target_triple=self.options.target_triple,
            env=self.options.env,
            warning_handler=self.options.warning_handler,
        )

    @staticmethod
    def verify(module: ir.Module) -> None:
        Codegen.verify_module(module)

    def emit_object(self, module: ir.Module, *, optimization: int = 0) -> bytes:
        return Codegen.compile_module(
            module,
            target_triple=self.options.target_triple,
            optimization=optimization,
        )
