import ast as python_ast
import ctypes
import json
import re
import warnings
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Callable, Mapping

from llvmlite import ir
from llvmlite.ir import instructions

from . import Backend
from .AST import (
    AddressOf,
    ArrayLiteral,
    Assignment,
    BinaryOperation,
    Block,
    BlockStatement,
    BooleanLiteral,
    BreakStatement,
    Call,
    Cast,
    ContinueStatement,
    DefineMacro,
    EntryPoint,
    ExposeDeclaration,
    Expression,
    ExpressionStatement,
    EnumDeclaration,
    ForeignDeclaration,
    ForStatement,
    FunctionDeclaration,
    Identifier,
    IndexAccess,
    IfStatement,
    ImportDeclaration,
    LoopStatement,
    MatchStatement,
    MessageMacro,
    MetaValue,
    OperatorDirective,
    MemberAccess,
    ModuleDeclaration,
    NullLiteral,
    NumberLiteral,
    Program,
    RawStatement,
    ReturnStatement,
    Statement,
    StructDeclaration,
    StructLiteral,
    TextLiteral,
    TypeSpec,
    UnaryOperation,
    VariableDeclaration,
    WhileStatement,
    UnionDeclaration,
)
from .Lexer import Lexer, LexerError
from .Parser import ParseError, Parser
from .Token import TOKEN_TYPE

_INTEGER_TOKENS = {
    TOKEN_TYPE.INTEGER,
    TOKEN_TYPE.BINARY,
    TOKEN_TYPE.OCTAL,
    TOKEN_TYPE.HEXADECIMAL,
}
_BASES = {
    TOKEN_TYPE.INTEGER: 10,
    TOKEN_TYPE.BINARY: 2,
    TOKEN_TYPE.OCTAL: 8,
    TOKEN_TYPE.HEXADECIMAL: 16,
}
_MODULE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class NitroCompileWarning(UserWarning):
    """A warning emitted by a Nitro compile-time macro."""


class CodegenError(Exception):
    """Raised when an AST node cannot be lowered to LLVM IR."""

    def __init__(
        self,
        message: str,
        source_path: str | None = None,
        line: int | None = None,
        column: int | None = None,
        source_line: str | None = None,
    ) -> None:
        self.message = message
        self.source_path = source_path
        self.line = line
        self.column = column
        self.source_line = source_line
        super().__init__(message)

    def __str__(self) -> str:
        if self.source_path is None:
            return self.message
        if self.line is None or self.column is None:
            return f"{self.source_path}: {self.message}"
        pointer = " " * max(self.column - 1, 0) + "^"
        detail = f"{self.source_path}:{self.line}:{self.column}: {self.message}"
        if self.source_line is not None:
            return f"{detail}\n{self.source_line}\n{pointer}"
        return detail


@dataclass(frozen=True)
class GlobalSymbol:
    path: tuple[str, ...]
    declaration: VariableDeclaration | ForeignDeclaration
    spec: TypeSpec
    pointer: ir.GlobalVariable
    value_type: ir.Type


@dataclass(frozen=True)
class ModuleInfo:
    path: tuple[str, ...]
    exported: bool


@dataclass(frozen=True)
class FunctionSymbol:
    path: tuple[str, ...]
    declaration: FunctionDeclaration | ForeignDeclaration
    function: ir.Function
    return_type: TypeSpec
    parameter_types: tuple[TypeSpec, ...]


@dataclass
class AggregateInfo:
    name: str
    kind: str
    definition: StructDeclaration | UnionDeclaration | EnumDeclaration
    llvm_type: ir.Type | None = None
    fields: tuple[tuple[VariableDeclaration, ir.Type], ...] = ()
    underlying_spec: TypeSpec | None = None
    building: bool = False
    complete: bool = False
    generic_parameters: tuple[str, ...] = ()
    path: tuple[str, ...] = ()
    generic_arguments: tuple[TypeSpec, ...] = ()


class VolatileLoad(instructions.LoadInstr):
    def descr(self, buf):
        (ptr,) = self.operands
        align = f", align {self.align}" if self.align is not None else ""
        buf.append(
            f"load volatile {self.type}, {ptr.type} {ptr.get_reference()}{align}"
            f"{self._stringify_metadata(leading_comma=True)}\n"
        )


class VolatileStore(instructions.StoreInstr):
    def __init__(self, parent, value, ptr, align=None):
        super().__init__(parent, value, ptr)
        self.align = align

    def descr(self, buf):
        value, ptr = self.operands
        align = f", align {self.align}" if self.align is not None else ""
        buf.append(
            f"store volatile {value.type} {value.get_reference()}, "
            f"{ptr.type} {ptr.get_reference()}{align}"
            f"{self._stringify_metadata(leading_comma=True)}\n"
        )


__all__ = [name for name in globals() if not name.startswith("__")]
