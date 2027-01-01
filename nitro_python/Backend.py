"""LLVM verification, target setup, optimization, and object emission."""

from __future__ import annotations

import llvmlite.binding as llvm
from llvmlite import ir


class BackendError(Exception):
    """Raised when LLVM cannot verify or emit a module for a target."""


def default_target_triple() -> str:
    return llvm.get_default_triple()


def _target_machine(target_triple: str | None = None, *, optimization: int = 0):
    """Create the LLVM target machine used by backend operations."""
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    triple = target_triple or default_target_triple()
    try:
        target = llvm.Target.from_triple(triple)
        return triple, target.create_target_machine(reloc="static", opt=optimization)
    except (RuntimeError, ValueError) as error:
        raise BackendError(f"cannot create target {triple!r}: {error}") from error


def target_data(target_triple: str | None = None):
    _, machine = _target_machine(target_triple)
    return machine.target_data


def verify_module(module: ir.Module) -> llvm.ModuleRef:
    try:
        parsed_module = llvm.parse_assembly(str(module))
        parsed_module.verify()
        return parsed_module
    except RuntimeError as error:
        raise BackendError(f"LLVM module verification failed: {error}") from error


def compile_module(
    module: ir.Module, target_triple: str | None = None, optimization: int = 0
) -> bytes:
    if (
        not isinstance(optimization, int)
        or isinstance(optimization, bool)
        or not 0 <= optimization <= 3
    ):
        raise BackendError("optimization level must be between 0 and 3")

    triple, target_machine = _target_machine(target_triple, optimization=optimization)

    try:
        parsed_module = llvm.parse_assembly(str(module))
        parsed_module.triple = triple
        parsed_module.data_layout = str(target_machine.target_data)
        if optimization:
            tuning = llvm.create_pipeline_tuning_options(speed_level=optimization)
            pass_builder = llvm.create_pass_builder(target_machine, tuning)
            pass_builder.getModulePassManager().run(parsed_module, pass_builder)
        parsed_module.verify()
        return target_machine.emit_object(parsed_module)
    except RuntimeError as error:
        raise BackendError(
            f"LLVM object generation failed for {triple!r}: {error}"
        ) from error
