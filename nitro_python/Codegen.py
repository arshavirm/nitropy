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
        if self.source_path is None or self.line is None or self.column is None:
            return self.message
        pointer = " " * max(self.column - 1, 0) + "^"
        detail = f"{self.source_path}:{self.line}:{self.column}: {self.message}"
        if self.source_line is not None:
            return f"{detail}\n{self.source_line}\n{pointer}"
        return detail


@dataclass(frozen=True)
class _GlobalSymbol:
    path: tuple[str, ...]
    declaration: VariableDeclaration | ForeignDeclaration
    spec: TypeSpec
    pointer: ir.GlobalVariable
    value_type: ir.Type


@dataclass(frozen=True)
class _ModuleInfo:
    path: tuple[str, ...]
    exported: bool


@dataclass(frozen=True)
class _FunctionSymbol:
    path: tuple[str, ...]
    declaration: FunctionDeclaration | ForeignDeclaration
    function: ir.Function
    return_type: TypeSpec
    parameter_types: tuple[TypeSpec, ...]


@dataclass
class _AggregateInfo:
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


class _VolatileLoad(instructions.LoadInstr):
    def descr(self, buf):
        (ptr,) = self.operands
        align = f", align {self.align}" if self.align is not None else ""
        buf.append(
            f"load volatile {self.type}, {ptr.type} {ptr.get_reference()}{align}"
            f"{self._stringify_metadata(leading_comma=True)}\n"
        )


class _VolatileStore(instructions.StoreInstr):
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


class CodeGenerator:
    def __init__(
        self,
        module_name: str = "nitro",
        target_triple: str | None = None,
        env: Mapping[str, tuple[str, str] | str] | None = None,
        warning_handler: Callable[[str], None] | None = None,
    ) -> None:
        self.module = ir.Module(name=module_name)
        self.target_triple = target_triple or Backend.default_target_triple()
        if target_triple:
            self.module.triple = target_triple
        self._target_data = None
        self._env_definitions = dict(env or {})
        self._env_values: dict[str, tuple[TypeSpec, Expression]] = {}
        self._warning_handler = warning_handler
        self._handled_macro_warnings: set[int] = set()
        self._current_module_path: tuple[str, ...] = ()
        self._source_programs: dict[str, Program] = {}
        self.builder: ir.IRBuilder | None = None
        self.variables: dict[str, tuple[ir.Value, ir.Type, bool, TypeSpec]] = {}
        self._scopes: list[set[str]] = []
        self._string_index = 0
        self._loop_targets: list[tuple[ir.Block, ir.Block]] = []
        self.functions: dict[str, _FunctionSymbol] = {}
        self.generic_functions: dict[
            str, tuple[tuple[str, ...], FunctionDeclaration]
        ] = {}
        self._current_return_type: TypeSpec | None = None
        self._aggregate_infos: dict[str, _AggregateInfo] = {}
        self._inline_aggregate_infos: dict[int, _AggregateInfo] = {}
        self._aggregate_infos_by_ir_type: dict[int, _AggregateInfo] = {}
        self._enum_values: dict[str, tuple[ir.Constant, str]] = {}
        self._anonymous_llvm_type_index = 0
        self._diagnostic_module: str | None = None
        self._operator_directives: dict[
            tuple[TOKEN_TYPE, str, str], _FunctionSymbol
        ] = {}

    def _environment_binding(self, name: str) -> tuple[TypeSpec, Expression]:
        existing = self._env_values.get(name)
        if existing is not None:
            return existing
        try:
            definition = self._env_definitions[name]
        except KeyError as error:
            raise CodegenError(
                f"no compile-time environment value named {name!r}"
            ) from error
        if isinstance(definition, tuple):
            if len(definition) != 2:
                raise CodegenError(
                    f"environment value {name!r} must contain a type and value"
                )
            definition = f"{definition[0]}:{definition[1]}"
        try:
            parser = Parser(Lexer(definition).tokenize())
            type_spec = parser.parse_type_spec(
                allow_qualifiers=True, allow_alignment=True
            )
            parser.expect(
                TOKEN_TYPE.COLON, "':' between the environment type and value"
            )
            expression = parser.parse_expression()
            if parser.current.type != TOKEN_TYPE.EOF:
                raise CodegenError(
                    f"invalid compile-time environment value for {name!r}"
                )
        except (LexerError, ParseError) as error:
            raise CodegenError(
                f"invalid compile-time environment value for {name!r}: {error}"
            ) from error
        if type_spec.name == "void" and type_spec.pointer_depth == 0:
            raise CodegenError("a compile-time environment value cannot have type void")
        result = (type_spec, expression)
        self._env_values[name] = result
        return result

    def _target_layout(self):
        if self._target_data is None:
            try:
                self._target_data = Backend.target_data(self.target_triple)
            except Backend.BackendError as error:
                raise CodegenError(str(error)) from error
        return self._target_data

    def _include_text(self, path_text: str, module_path: tuple[str, ...]) -> str:
        program = self._source_programs.get(module_path[0]) if module_path else None
        base = (
            Path(program.source_path).parent
            if program and program.source_path
            else Path.cwd()
        )
        include_path = (base / path_text).resolve()
        try:
            return include_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            raise CodegenError(f"cannot include {path_text!r}: {error}") from error

    def _meta_value(
        self, expression: MetaValue, module_path: tuple[str, ...] | None = None
    ) -> object:
        path = module_path or self._current_module_path
        if expression.name == "module":
            return ".".join(path) if path else Path(self.module.name).stem
        if expression.name == "target":
            return self.target_triple
        if expression.name == "size":
            if expression.type_argument is None:
                raise CodegenError("$size requires a type")
            value_type = self._value_type(expression.type_argument)
            try:
                return value_type.get_abi_size(self._target_layout())
            except (AttributeError, TypeError, ValueError) as error:
                raise CodegenError(
                    f"cannot determine the size of {self._type_name(expression.type_argument)}"
                ) from error
        if expression.name in {"include", "env"}:
            if not isinstance(expression.value_argument, TextLiteral):
                raise CodegenError(f"${expression.name} requires a string literal")
            try:
                key = self._decode_text(expression.value_argument).decode("utf-8")
            except UnicodeDecodeError as error:
                raise CodegenError(
                    f"${expression.name} argument must be valid UTF-8"
                ) from error
            if expression.name == "include":
                return self._include_text(key, path)
            _, value_expression = self._environment_binding(key)
            return self._compile_time_value(value_expression, path)
        raise CodegenError(f"unsupported compile-time meta ${expression.name}")

    def _compile_time_value(
        self, expression: Expression, module_path: tuple[str, ...]
    ) -> object:
        if isinstance(expression, BooleanLiteral):
            return expression.value
        if isinstance(expression, TextLiteral):
            raw = self._decode_text(expression)
            if expression.token_type == TOKEN_TYPE.CHARACTER:
                if len(raw) != 1:
                    raise CodegenError("a character literal must encode to one byte")
                return raw[0]
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError as error:
                raise CodegenError(
                    "compile-time strings must be valid UTF-8"
                ) from error
        if isinstance(expression, NumberLiteral):
            if expression.token_type == TOKEN_TYPE.FLOAT:
                return float(expression.value)
            value = self._integer_literal_value(expression)
            if value is not None:
                return value
        if isinstance(expression, MetaValue):
            return self._meta_value(expression, module_path)
        if isinstance(expression, UnaryOperation):
            value = self._compile_time_value(expression.operand, module_path)
            if expression.operator == TOKEN_TYPE.PLUS and (
                type(value) is int or isinstance(value, float)
            ):
                return value
            if expression.operator == TOKEN_TYPE.MINUS and (
                type(value) is int or isinstance(value, float)
            ):
                return -value
            if expression.operator == TOKEN_TYPE.LOGICAL_NOT and isinstance(
                value, bool
            ):
                return not value
            if expression.operator == TOKEN_TYPE.BITWISE_NOT and type(value) is int:
                return ~value
        if isinstance(expression, BinaryOperation):
            left = self._compile_time_value(expression.left, module_path)
            right = self._compile_time_value(expression.right, module_path)
            operator = expression.operator
            comparisons = {
                TOKEN_TYPE.IS_EQUAL: lambda: left == right,
                TOKEN_TYPE.IS_NOT_EQUAL: lambda: left != right,
                TOKEN_TYPE.LESSER_THAN: lambda: left < right,
                TOKEN_TYPE.IS_LESSER_EQUAL: lambda: left <= right,
                TOKEN_TYPE.GREATER_THAN: lambda: left > right,
                TOKEN_TYPE.IS_GREATER_EQUAL: lambda: left >= right,
            }
            if operator in comparisons:
                try:
                    return comparisons[operator]()
                except TypeError as error:
                    raise CodegenError(
                        "compile-time comparison operands have incompatible types"
                    ) from error
            if operator in {
                TOKEN_TYPE.LOGICAL_AND,
                TOKEN_TYPE.LOGICAL_OR,
                TOKEN_TYPE.LOGICAL_XOR,
            }:
                if not isinstance(left, bool) or not isinstance(right, bool):
                    raise CodegenError(
                        "compile-time logical operators need bool values"
                    )
                if operator == TOKEN_TYPE.LOGICAL_AND:
                    return left and right
                if operator == TOKEN_TYPE.LOGICAL_OR:
                    return left or right
                return left != right
            numeric_left = type(left) is int or isinstance(left, float)
            numeric_right = type(right) is int or isinstance(right, float)
            if numeric_left and numeric_right:
                integer_operands = type(left) is int and type(right) is int
                if (
                    operator
                    in {
                        TOKEN_TYPE.BITWISE_AND,
                        TOKEN_TYPE.BITWISE_OR,
                        TOKEN_TYPE.BITWISE_XOR,
                        TOKEN_TYPE.LEFT_BITSHIFT,
                        TOKEN_TYPE.RIGHT_BITSHIFT,
                        TOKEN_TYPE.PERCENT,
                    }
                    and not integer_operands
                ):
                    raise CodegenError(
                        "compile-time bitwise, shift, and remainder operators need integers"
                    )

                def integer_divide(dividend: int, divisor: int) -> int:
                    quotient = abs(dividend) // abs(divisor)
                    return quotient * (-1 if (dividend < 0) != (divisor < 0) else 1)

                operations = {
                    TOKEN_TYPE.PLUS: lambda: left + right,
                    TOKEN_TYPE.MINUS: lambda: left - right,
                    TOKEN_TYPE.ASTERISK: lambda: left * right,
                    TOKEN_TYPE.SLASH: lambda: (
                        left / right
                        if not integer_operands
                        else integer_divide(left, right)
                    ),
                    TOKEN_TYPE.PERCENT: lambda: (
                        left - integer_divide(left, right) * right
                    ),
                    TOKEN_TYPE.BITWISE_AND: lambda: left & right,
                    TOKEN_TYPE.BITWISE_OR: lambda: left | right,
                    TOKEN_TYPE.BITWISE_XOR: lambda: left ^ right,
                    TOKEN_TYPE.LEFT_BITSHIFT: lambda: left << right,
                    TOKEN_TYPE.RIGHT_BITSHIFT: lambda: left >> right,
                }
                operation = operations.get(operator)
                if operation is not None:
                    try:
                        return operation()
                    except (OverflowError, ValueError, ZeroDivisionError) as error:
                        raise CodegenError(
                            f"invalid compile-time operation: {error}"
                        ) from error
        raise CodegenError("expression is not a supported compile-time value")

    def _define_statements(
        self, statement: DefineMacro, module_path: tuple[str, ...]
    ) -> tuple[Statement, ...]:
        value = self._compile_time_value(statement.condition, module_path)
        if not isinstance(value, bool):
            raise CodegenError("a #define condition must evaluate to bool")
        return statement.body.statements if value else ()

    def _source_location(
        self, node: object, module_path: tuple[str, ...]
    ) -> tuple[str | None, int | None, int | None, str | None]:
        program = self._source_programs.get(module_path[0]) if module_path else None
        if (
            program is None
            or program.source_path is None
            or program.source_text is None
        ):
            return None, None, None, None
        positions = program.source_positions or {}
        position = positions.get(id(node))
        if position is None:
            return program.source_path, None, None, None
        line = program.source_text.count("\n", 0, position) + 1
        line_start = program.source_text.rfind("\n", 0, position) + 1
        column = position - line_start + 1
        source_lines = program.source_text.splitlines()
        source_line = source_lines[line - 1] if line <= len(source_lines) else ""
        return program.source_path, line, column, source_line

    def _macro_error(
        self, statement: MessageMacro, module_path: tuple[str, ...], message: str
    ) -> CodegenError:
        location = self._source_location(statement, module_path)
        if location[1] is None:
            return CodegenError(message, location[0])
        return CodegenError(message, *location)

    def _handle_message_macro(
        self, statement: MessageMacro, module_path: tuple[str, ...]
    ) -> None:
        message = self._decode_text(statement.message).decode("utf-8")
        if statement.kind == "error":
            raise self._macro_error(statement, module_path, message)
        if id(statement) in self._handled_macro_warnings:
            return
        self._handled_macro_warnings.add(id(statement))
        source_path, line, column, _ = self._source_location(statement, module_path)
        location = source_path or ".".join(module_path)
        if line is not None and column is not None:
            location = f"{location}:{line}:{column}"
        formatted = f"{location}: {message}"
        if self._warning_handler is not None:
            self._warning_handler(formatted)
        else:
            warnings.warn(formatted, NitroCompileWarning, stacklevel=2)

    def generate(
        self, node: Expression | Program, entry_name: str | None = None
    ) -> ir.Module:
        if isinstance(node, Program):
            source_module_name = Path(self.module.name).stem
            return self.generate_sources({source_module_name: node}, entry_name)

        self._current_module_path = (Path(self.module.name).stem,)
        result_info = self._infer_expression_type(node)
        if result_info is not None:
            result_type = result_info[0]
        else:
            result_type = (
                ir.DoubleType() if self._expression_is_float(node) else ir.IntType(64)
            )
        function = ir.Function(
            self.module, ir.FunctionType(result_type, ()), name="nitro_expr"
        )
        self.builder = ir.IRBuilder(function.append_basic_block(name="entry"))
        value, is_float = self._emit_expression(node)
        if isinstance(result_type, ir.DoubleType) and not is_float:
            value = self.builder.sitofp(value, ir.DoubleType())
        self.builder.ret(value)
        return self.module

    def generate_sources(
        self,
        programs: dict[str, Program],
        entry_name: str | None = None,
        library_mode: bool = False,
    ) -> ir.Module:
        """Compile a dependency set of file modules into one LLVM module."""
        self._source_programs = programs
        self._global_symbols: dict[tuple[str, ...], _GlobalSymbol] = {}
        self._module_infos: dict[tuple[str, ...], _ModuleInfo] = {}
        self._module_imports: dict[tuple[str, ...], list[ImportDeclaration]] = {}
        self._static_globals: set[tuple[str, ...]] = set()
        self._function_symbols: dict[tuple[str, ...], _FunctionSymbol] = {}
        self.generic_functions = {}
        self._generic_function_templates: dict[tuple[str, ...], FunctionDeclaration] = (
            {}
        )
        self._generic_function_variants: dict[
            tuple[tuple[str, ...], tuple[TypeSpec, ...]], _FunctionSymbol
        ] = {}
        self._emitted_function_ids: set[int] = set()
        self._foreign_functions: dict[str, tuple[ir.FunctionType, ir.Function]] = {}
        self._exposures: list[tuple[tuple[str, ...], ExposeDeclaration]] = []
        self._foreign_globals: dict[
            str, tuple[ir.Type, int | None, ir.GlobalVariable]
        ] = {}
        self._aggregate_infos = {}
        self._generic_aggregate_variants: dict[
            tuple[tuple[str, ...], tuple[TypeSpec, ...]], _AggregateInfo
        ] = {}
        self._inline_aggregate_infos = {}
        self._aggregate_infos_by_ir_type = {}
        self._enum_values = {}
        self._anonymous_llvm_type_index = 0
        self._operator_directives = {}

        for name, program in programs.items():
            if _MODULE_NAME.fullmatch(name) is None:
                raise CodegenError(f"invalid module name: {name!r}")
            root = (name,)
            self._module_infos[root] = _ModuleInfo(root, True)

        for name, program in programs.items():
            self._register_aggregate_declarations(
                (name,), program.statements or program.declarations
            )
        for info in tuple(self._aggregate_infos.values()):
            if not info.generic_parameters:
                self._complete_aggregate(info)

        for name, program in programs.items():
            root = (name,)
            self._register_module_contents(
                root, program.statements or program.declarations
            )

        self._validate_inline_recursion()

        external_names = set(self._foreign_globals) | set(self._foreign_functions)
        exposed_paths: set[tuple[str, ...]] = set()
        for module_path, exposure in self._exposures:
            symbol_path = (*module_path, exposure.local_name)
            exposed_key = (
                *symbol_path,
                *(self._type_key(item) for item in exposure.type_arguments),
            )
            if exposed_key in exposed_paths:
                raise CodegenError(
                    f"symbol {'.'.join(symbol_path)!r} is exposed more than once"
                )
            exposed_paths.add(exposed_key)
            symbol = self._global_symbols.get(symbol_path)
            function_symbol = self._function_symbols.get(symbol_path)
            if exposure.type_arguments:
                template = self._generic_function_templates.get(symbol_path)
                if template is None:
                    raise CodegenError(
                        f"unknown generic function {'.'.join(symbol_path)!r}"
                    )
                function_symbol = self._instantiate_generic_function(
                    symbol_path, template, exposure.type_arguments
                )
            elif symbol_path in self._generic_function_templates:
                raise CodegenError("exposing a generic function requires a variant")
            if symbol is None and function_symbol is None:
                raise CodegenError(f"unknown expose target {'.'.join(symbol_path)!r}")
            if exposure.external_name in external_names:
                raise CodegenError(
                    f"external symbol name {exposure.external_name!r} is already in use"
                )
            target_value = (
                symbol.pointer if symbol is not None else function_symbol.function
            )
            existing_value = self.module.globals.get(exposure.external_name)
            if existing_value is not None and existing_value is not target_value:
                raise CodegenError(
                    f"external symbol name {exposure.external_name!r} conflicts with another symbol"
                )
            external_names.add(exposure.external_name)
            if symbol is not None:
                if not isinstance(symbol.declaration, VariableDeclaration):
                    raise CodegenError("a foreign variable cannot be exposed again")
                symbol.pointer.name = exposure.external_name
                symbol.pointer.linkage = "external"
            else:
                if not isinstance(function_symbol.declaration, FunctionDeclaration):
                    raise CodegenError("a foreign function cannot be exposed again")
                function_symbol.function.name = exposure.external_name
                function_symbol.function.linkage = "external"

        for path, symbol in self._global_symbols.items():
            if isinstance(symbol.declaration, ForeignDeclaration):
                continue
            spec = symbol.spec
            previous_module = self._current_module_path
            self._current_module_path = path[:-1]
            try:
                value = self._constant_initializer(
                    symbol.declaration.initializer, symbol.value_type, spec
                )
            finally:
                self._current_module_path = previous_module
            if value is not None:
                symbol.pointer.initializer = value
                self._static_globals.add(path)
            elif spec.is_const:
                raise CodegenError(
                    f"const module variable {'.'.join(path)!r} needs a constant initializer"
                )

        self._emit_function_bodies()

        entries = [
            (module_name, entry)
            for module_name, program in programs.items()
            for entry in program.entries
        ]
        selected: tuple[str, EntryPoint] | None = None
        if library_mode:
            selected = None
        elif entry_name is not None:
            matches = [
                (module_name, entry)
                for module_name, entry in entries
                if entry.name == entry_name
            ]
            if not matches:
                available = ", ".join(entry.name for _, entry in entries) or "none"
                raise CodegenError(
                    f"entry {entry_name!r} does not exist; available entries: {available}"
                )
            if len(matches) != 1:
                raise CodegenError(f"entry {entry_name!r} is declared more than once")
            selected = matches[0]
        elif entries:
            if len(entries) > 1:
                available = ", ".join(entry.name for _, entry in entries)
                raise CodegenError(
                    f"an entry name is required; available entries: {available}"
                )
            raise CodegenError(
                "an entry name is required when compiling a program with entries"
            )

        if selected is not None:
            function_name = selected[1].name
            if function_name in external_names or function_name in self.module.globals:
                raise CodegenError(
                    f"entry symbol {function_name!r} conflicts with another external symbol"
                )
            function = ir.Function(
                self.module, ir.FunctionType(ir.VoidType(), ()), name=function_name
            )
            self.builder = ir.IRBuilder(function.append_basic_block(name="entry"))

            for module_name, program in programs.items():
                root = (module_name,)
                self._diagnostic_module = module_name
                self.variables = self._visible_variables(root)
                self.functions = self._visible_functions(root)
                self.generic_functions = self._visible_generic_functions(root)
                self._emit_module_initializers(
                    root, program.statements or program.declarations
                )

            for module_name, program in programs.items():
                root = (module_name,)
                self.variables = self._visible_variables(root)
                self.functions = self._visible_functions(root)
                self.generic_functions = self._visible_generic_functions(root)
                self._emit_runtime_statements(
                    root, program.statements or program.declarations
                )

            module_name, entry = selected
            self._diagnostic_module = module_name
            self._current_module_path = (module_name,)
            self.variables = self._visible_variables((module_name,))
            self.functions = self._visible_functions((module_name,))
            self.generic_functions = self._visible_generic_functions((module_name,))
            self._emit_statements(entry.statements)
            self.builder.ret_void()
            self._emit_function_bodies()
        return self.module

    def _register_module_contents(
        self, module_path: tuple[str, ...], statements: tuple[Statement, ...]
    ) -> None:
        self._module_imports.setdefault(module_path, [])
        for statement in statements:
            if isinstance(statement, DefineMacro):
                self._register_module_contents(
                    module_path, self._define_statements(statement, module_path)
                )
            elif isinstance(statement, MessageMacro):
                self._handle_message_macro(statement, module_path)
            elif isinstance(statement, OperatorDirective):
                self._register_operator_directive(module_path, statement)
            elif isinstance(statement, ImportDeclaration):
                self._module_imports[module_path].append(statement)
            elif isinstance(statement, VariableDeclaration):
                symbol_path = (*module_path, statement.name)
                if (
                    symbol_path in self._global_symbols
                    or symbol_path in self._function_symbols
                    or symbol_path in self._generic_function_templates
                ):
                    raise CodegenError(
                        f"duplicate module symbol: {'.'.join(symbol_path)}"
                    )
                spec = self._effective_global_spec(statement)
                if spec.is_const and statement.initializer is None:
                    raise CodegenError(
                        f"const variable {statement.name!r} needs an initializer"
                    )
                value_type = self._value_type(spec)
                pointer = ir.GlobalVariable(
                    self.module, value_type, name=self._mangle(symbol_path)
                )
                pointer.linkage = "linkonce_odr" if statement.exported else "internal"
                pointer.global_constant = spec.is_const
                if spec.alignment is not None:
                    pointer.align = spec.alignment
                pointer.initializer = ir.Constant(value_type, None)
                self._global_symbols[symbol_path] = _GlobalSymbol(
                    symbol_path, statement, spec, pointer, value_type
                )
            elif isinstance(statement, ForeignDeclaration):
                symbol_path = (*module_path, statement.name)
                if (
                    symbol_path in self._global_symbols
                    or symbol_path in self._function_symbols
                    or symbol_path in self._generic_function_templates
                ):
                    raise CodegenError(
                        f"duplicate module symbol: {'.'.join(symbol_path)}"
                    )
                spec = statement.type_spec
                if spec.is_function:
                    if statement.name in self._foreign_globals:
                        raise CodegenError(
                            f"foreign symbol {statement.name!r} is declared as both a variable and a function"
                        )
                    signature = self._function_type(
                        spec.function_return, spec.function_parameters
                    )
                    existing_function = self._foreign_functions.get(statement.name)
                    if existing_function is not None:
                        previous_type, function = existing_function
                        if previous_type != signature:
                            raise CodegenError(
                                f"conflicting declarations for foreign function {statement.name!r}"
                            )
                    else:
                        function = ir.Function(
                            self.module, signature, name=statement.name
                        )
                        self._foreign_functions[statement.name] = (signature, function)
                    self._function_symbols[symbol_path] = _FunctionSymbol(
                        symbol_path,
                        statement,
                        function,
                        spec.function_return,
                        spec.function_parameters,
                    )
                    continue
                if spec.is_array and spec.array_size is None:
                    raise CodegenError(
                        "a foreign array declaration needs an explicit size"
                    )
                if statement.name in self._foreign_functions:
                    raise CodegenError(
                        f"foreign symbol {statement.name!r} is declared as both a variable and a function"
                    )
                value_type = self._value_type(spec)
                existing = self._foreign_globals.get(statement.name)
                if existing is not None:
                    previous_type, previous_alignment, pointer = existing
                    if (
                        previous_type != value_type
                        or previous_alignment != spec.alignment
                    ):
                        raise CodegenError(
                            f"conflicting declarations for foreign symbol {statement.name!r}"
                        )
                else:
                    pointer = ir.GlobalVariable(
                        self.module, value_type, name=statement.name
                    )
                    pointer.linkage = "external"
                    pointer.global_constant = spec.is_const
                    if spec.alignment is not None:
                        pointer.align = spec.alignment
                    self._foreign_globals[statement.name] = (
                        value_type,
                        spec.alignment,
                        pointer,
                    )
                self._global_symbols[symbol_path] = _GlobalSymbol(
                    symbol_path, statement, spec, pointer, value_type
                )
            elif isinstance(statement, ExposeDeclaration):
                self._exposures.append((module_path, statement))
            elif isinstance(statement, FunctionDeclaration):
                symbol_path = (*module_path, statement.name)
                if (
                    symbol_path in self._global_symbols
                    or symbol_path in self._function_symbols
                    or symbol_path in self._generic_function_templates
                ):
                    raise CodegenError(
                        f"duplicate module symbol: {'.'.join(symbol_path)}"
                    )
                if statement.generic_parameters:
                    self._generic_function_templates[symbol_path] = statement
                    continue
                parameter_types = tuple(
                    parameter.type_spec for parameter in statement.parameters
                )
                function_type = self._function_type(
                    statement.return_type, parameter_types
                )
                function = ir.Function(
                    self.module, function_type, name=self._mangle(symbol_path)
                )
                if statement.inlined:
                    function.attributes.add("alwaysinline")
                function.linkage = "linkonce_odr" if statement.exported else "internal"
                self._function_symbols[symbol_path] = _FunctionSymbol(
                    symbol_path,
                    statement,
                    function,
                    statement.return_type,
                    parameter_types,
                )
            elif isinstance(statement, ModuleDeclaration):
                child_path = (*module_path, statement.name)
                if child_path in self._module_infos:
                    raise CodegenError(f"duplicate module: {'.'.join(child_path)}")
                self._module_infos[child_path] = _ModuleInfo(
                    child_path, statement.exported
                )
                self._register_module_contents(child_path, statement.statements)

    def _register_operator_directive(
        self, module_path: tuple[str, ...], directive: OperatorDirective
    ) -> None:
        specs = (
            directive.left_type,
            directive.right_type,
            directive.return_type,
        )
        if any(
            spec.pointer_depth or spec.is_array or spec.is_function for spec in specs
        ):
            raise CodegenError(
                "arithmetic directive types cannot be pointers, arrays, or functions"
            )
        if any(spec.name == "void" for spec in specs):
            raise CodegenError("arithmetic directive types cannot be void")

        primitive_names = {
            "i8",
            "u8",
            "i16",
            "u16",
            "i32",
            "u32",
            "i64",
            "u64",
            "i128",
            "u128",
            "f32",
            "f64",
            "bool",
            "isize",
            "usize",
            "void",
        }
        if (
            directive.left_type.name in primitive_names
            and directive.right_type.name in primitive_names
        ):
            raise CodegenError(
                "an arithmetic directive must include at least one custom operand type"
            )

        left_name = self._type_name(directive.left_type)
        right_name = self._type_name(directive.right_type)
        key = (directive.operator, left_name, right_name)
        if key in self._operator_directives:
            raise CodegenError(
                f"duplicate @{directive.operator.name.lower()} directive for "
                f"{left_name} and {right_name}"
            )

        generated_name = f"__nitro_directive_{len(self._operator_directives)}"
        result_declaration = VariableDeclaration(
            directive.return_type, directive.return_name, None
        )
        body = Block(
            (
                result_declaration,
                *directive.body.statements,
                ReturnStatement(Identifier(directive.return_name)),
            )
        )
        function_declaration = FunctionDeclaration(
            directive.return_type,
            generated_name,
            (
                VariableDeclaration(directive.left_type, directive.left_name, None),
                VariableDeclaration(directive.right_type, directive.right_name, None),
            ),
            body,
        )
        self._register_module_contents(module_path, (function_declaration,))
        symbol_path = (*module_path, generated_name)
        self._operator_directives[key] = self._function_symbols[symbol_path]

    def _register_aggregate_declarations(
        self, module_path: tuple[str, ...], statements: tuple[Statement, ...]
    ) -> None:
        for statement in statements:
            if isinstance(statement, DefineMacro):
                self._register_aggregate_declarations(
                    module_path, self._define_statements(statement, module_path)
                )
            elif isinstance(statement, MessageMacro):
                self._handle_message_macro(statement, module_path)
            elif isinstance(statement, ModuleDeclaration):
                self._register_aggregate_declarations(
                    (*module_path, statement.name), statement.statements
                )
            elif isinstance(
                statement, (StructDeclaration, UnionDeclaration, EnumDeclaration)
            ):
                self._register_named_aggregate(module_path, statement)

    def _register_named_aggregate(
        self,
        module_path: tuple[str, ...],
        definition: StructDeclaration | UnionDeclaration | EnumDeclaration,
    ) -> None:
        if definition.name is None:
            return
        name = definition.name
        if name in self._aggregate_infos:
            raise CodegenError(f"duplicate type name: {name}")
        if isinstance(definition, StructDeclaration):
            kind = "struct"
        elif isinstance(definition, UnionDeclaration):
            kind = "union"
        else:
            kind = "enum"
        generic_parameters = getattr(definition, "generic_parameters", ())
        if kind == "enum" or generic_parameters:
            llvm_type = None
            underlying_spec = definition.value_type if kind == "enum" else None
        else:
            llvm_name = self._mangle((*module_path, name))
            llvm_type = self.module.context.get_identified_type(llvm_name)
            underlying_spec = None
        info = _AggregateInfo(
            name,
            kind,
            definition,
            llvm_type,
            (),
            underlying_spec,
            generic_parameters=generic_parameters,
            path=(*module_path, name),
        )
        self._aggregate_infos[name] = info
        if isinstance(definition, (StructDeclaration, UnionDeclaration)):
            for nested in definition.nested_types:
                self._register_named_aggregate(module_path, nested)

    def _inline_aggregate_info(
        self,
        definition: StructDeclaration | UnionDeclaration | EnumDeclaration,
    ) -> _AggregateInfo:
        key = id(definition)
        existing = self._inline_aggregate_infos.get(key)
        if existing is not None:
            self._complete_aggregate(existing)
            return existing
        self._anonymous_llvm_type_index += 1
        name = f"__nitro_inline_{self._anonymous_llvm_type_index}"
        if isinstance(definition, StructDeclaration):
            kind = "struct"
        elif isinstance(definition, UnionDeclaration):
            kind = "union"
        else:
            kind = "enum"
        if kind == "enum":
            llvm_type = None
            underlying_spec = definition.value_type
        else:
            llvm_type = self.module.context.get_identified_type(name)
            underlying_spec = None
        info = _AggregateInfo(name, kind, definition, llvm_type, (), underlying_spec)
        self._inline_aggregate_infos[key] = info
        if isinstance(definition, (StructDeclaration, UnionDeclaration)):
            for nested in definition.nested_types:
                self._register_named_aggregate((name,), nested)
        self._complete_aggregate(info)
        return info

    def _complete_aggregate(self, info: _AggregateInfo) -> None:
        if info.complete:
            return
        if info.building:
            raise CodegenError(f"aggregate type {info.name!r} contains itself by value")
        info.building = True
        try:
            if isinstance(info.definition, EnumDeclaration):
                value_type = self._value_type(info.definition.value_type)
                if not isinstance(value_type, ir.IntType) or value_type.width == 1:
                    raise CodegenError("enum value types must be integer types")
                info.llvm_type = value_type
                seen_members: set[str] = set()
                for member in info.definition.members:
                    if member.name in seen_members:
                        raise CodegenError(f"duplicate enum member: {member.name}")
                    seen_members.add(member.name)
                    value = self._enum_integer_value(member.value)
                    constant = self._integer_constant(
                        value,
                        value_type,
                        info.definition.value_type.name.startswith("u")
                        or info.definition.value_type.name == "usize",
                        str(value),
                    )
                    self._enum_values[f"{info.name}.{member.name}"] = (
                        constant,
                        info.definition.value_type.name,
                    )
            else:
                fields = info.definition.fields
                field_names: set[str] = set()
                field_values: list[tuple[VariableDeclaration, ir.Type]] = []
                for field in fields:
                    if field.name in field_names:
                        raise CodegenError(
                            f"duplicate field {field.name!r} in type {info.name!r}"
                        )
                    field_names.add(field.name)
                    field_info = self._aggregate_info_for_spec(field.type_spec)
                    if (
                        field_info is not None
                        and field_info.building
                        and field.type_spec.pointer_depth == 0
                    ):
                        raise CodegenError(
                            f"aggregate type {info.name!r} contains recursive field "
                            f"{field.name!r} by value"
                        )
                    field_type = self._value_type(field.type_spec)
                    if (
                        field.type_spec.name == "void"
                        and not field.type_spec.pointer_depth
                    ):
                        raise CodegenError("a field cannot have type void")
                    field_values.append((field, field_type))
                info.fields = tuple(field_values)
                if not isinstance(info.llvm_type, ir.IdentifiedStructType):
                    raise CodegenError(f"invalid aggregate type {info.name!r}")
                if info.kind == "struct":
                    info.llvm_type.set_body(
                        *(field_type for _, field_type in field_values)
                    )
                else:
                    if not field_values:
                        raise CodegenError("a union must contain at least one field")
                    layouts = [
                        self._type_layout(field_type) for _, field_type in field_values
                    ]
                    max_size = max(size for size, _ in layouts)
                    max_alignment = max(alignment for _, alignment in layouts)
                    align_index = max(
                        range(len(layouts)), key=lambda index: layouts[index][1]
                    )
                    align_type = field_values[align_index][1]
                    align_size = layouts[align_index][0]
                    union_size = self._round_up(max_size, max_alignment)
                    padding = union_size - align_size
                    body = [align_type]
                    if padding:
                        body.append(ir.ArrayType(ir.IntType(8), padding))
                    info.llvm_type.set_body(*body)
            info.complete = True
            if info.llvm_type is not None and info.kind != "enum":
                self._aggregate_infos_by_ir_type[id(info.llvm_type)] = info
        finally:
            info.building = False

    @staticmethod
    def _round_up(size: int, alignment: int) -> int:
        return (size + alignment - 1) // alignment * alignment

    def _type_layout(self, value_type: ir.Type) -> tuple[int, int]:
        if isinstance(value_type, ir.IntType):
            size = max(1, (value_type.width + 7) // 8)
            return size, min(16, 1 << (size - 1).bit_length())
        if isinstance(value_type, ir.FloatType):
            return 4, 4
        if isinstance(value_type, ir.DoubleType):
            return 8, 8
        if isinstance(value_type, ir.PointerType):
            size = ctypes.sizeof(ctypes.c_void_p)
            return size, size
        if isinstance(value_type, ir.ArrayType):
            size, alignment = self._type_layout(value_type.element)
            stride = self._round_up(size, alignment)
            return stride * value_type.count, alignment
        if isinstance(value_type, ir.IdentifiedStructType):
            info = self._aggregate_infos_by_ir_type.get(id(value_type))
            if info is None or info.kind == "enum":
                raise CodegenError(f"cannot determine layout for {value_type}")
            if info.kind == "union":
                layouts = [
                    self._type_layout(field_type) for _, field_type in info.fields
                ]
                alignment = max(item[1] for item in layouts)
                return (
                    self._round_up(max(item[0] for item in layouts), alignment),
                    alignment,
                )
            size = 0
            alignment = 1
            for _, field_type in info.fields:
                field_size, field_alignment = self._type_layout(field_type)
                size = self._round_up(size, field_alignment) + field_size
                alignment = max(alignment, field_alignment)
            return self._round_up(size, alignment), alignment
        if isinstance(value_type, ir.LiteralStructType):
            size = 0
            alignment = 1
            for field_type in value_type.elements:
                field_size, field_alignment = self._type_layout(field_type)
                size = self._round_up(size, field_alignment) + field_size
                alignment = max(alignment, field_alignment)
            return self._round_up(size, alignment), alignment
        raise CodegenError(f"cannot determine layout for {value_type}")

    def _enum_integer_value(self, expression: Expression) -> int:
        if isinstance(expression, NumberLiteral):
            value = self._integer_literal_value(expression)
            if value is not None:
                return value
        if isinstance(expression, UnaryOperation) and isinstance(
            expression.operand, NumberLiteral
        ):
            value = self._integer_literal_value(expression.operand)
            if value is not None and expression.operator in {
                TOKEN_TYPE.PLUS,
                TOKEN_TYPE.MINUS,
            }:
                return value if expression.operator == TOKEN_TYPE.PLUS else -value
        raise CodegenError("enum members require an integer literal value")

    @staticmethod
    def _mangle(path: tuple[str, ...]) -> str:
        return "__nitro_" + "_".join(f"{len(part)}{part}" for part in path)

    def _function_type(
        self, return_spec: TypeSpec, parameter_specs: tuple[TypeSpec, ...]
    ) -> ir.FunctionType:
        is_void = return_spec.name == "void" and not return_spec.pointer_depth
        return_type = ir.VoidType() if is_void else self._value_type(return_spec)
        parameter_types = tuple(self._value_type(spec) for spec in parameter_specs)
        return ir.FunctionType(return_type, parameter_types)

    def _emit_function_bodies(self) -> None:
        while True:
            pending = [
                *self._function_symbols.values(),
                *self._generic_function_variants.values(),
            ]
            symbol = next(
                (
                    item
                    for item in pending
                    if id(item) not in self._emitted_function_ids
                ),
                None,
            )
            if symbol is None:
                break
            self._emitted_function_ids.add(id(symbol))
            if not isinstance(symbol.declaration, FunctionDeclaration):
                continue
            declaration = symbol.declaration
            self._diagnostic_module = symbol.path[0]
            self._current_module_path = symbol.path[:-1]
            self.builder = ir.IRBuilder(symbol.function.append_basic_block("entry"))
            self.variables = self._visible_variables(symbol.path[:-1])
            self.functions = self._visible_functions(symbol.path[:-1])
            self.generic_functions = self._visible_generic_functions(symbol.path[:-1])
            self._current_return_type = symbol.return_type
            self._scopes.append(set())
            try:
                for parameter, argument in zip(
                    declaration.parameters, symbol.function.args
                ):
                    argument.name = parameter.name
                    value_type = self._value_type(parameter.type_spec)
                    slot = self.builder.alloca(value_type, name=parameter.name)
                    self.builder.store(argument, slot)
                    self.variables[parameter.name] = (
                        slot,
                        value_type,
                        parameter.type_spec.is_volatile,
                        parameter.type_spec,
                    )
                    self._scopes[-1].add(parameter.name)
                self._emit_statements(declaration.body.statements)
                if not self.builder.block.is_terminated:
                    if (
                        symbol.return_type.name == "void"
                        and not symbol.return_type.pointer_depth
                    ):
                        self.builder.ret_void()
                    else:
                        raise CodegenError(
                            f"function {declaration.name!r} may finish without returning a value"
                        )
            finally:
                self._scopes.pop()
        self._current_return_type = None

    def _instantiate_generic_function(
        self,
        path: tuple[str, ...],
        template: FunctionDeclaration,
        arguments: tuple[TypeSpec, ...],
    ) -> _FunctionSymbol:
        if len(arguments) != len(template.generic_parameters):
            raise CodegenError(
                f"generic function {template.name!r} expects "
                f"{len(template.generic_parameters)} type argument(s), got {len(arguments)}"
            )
        key = (path, arguments)
        existing = self._generic_function_variants.get(key)
        if existing is not None:
            return existing
        mapping = dict(zip(template.generic_parameters, arguments))
        specialized = self._substitute_generic(template, mapping)
        specialized = replace(specialized, generic_parameters=())
        parameter_types = tuple(item.type_spec for item in specialized.parameters)
        function_type = self._function_type(specialized.return_type, parameter_types)
        variant_path = (
            *path,
            "variant",
            *(self._type_key(item) for item in arguments),
        )
        function = ir.Function(
            self.module,
            function_type,
            name=self._mangle(variant_path),
        )
        function.linkage = "linkonce_odr" if template.exported else "internal"
        if template.inlined:
            function.attributes.add("alwaysinline")
        symbol = _FunctionSymbol(
            path,
            specialized,
            function,
            specialized.return_type,
            parameter_types,
        )
        self._generic_function_variants[key] = symbol
        return symbol

    def _visible_generic_functions(
        self, context: tuple[str, ...]
    ) -> dict[str, tuple[tuple[str, ...], FunctionDeclaration]]:
        visible: dict[str, tuple[tuple[str, ...], FunctionDeclaration]] = {}

        def bind(name, path, declaration):
            existing = visible.get(name)
            if existing is not None and existing[0] != path:
                raise CodegenError(f"ambiguous imported or module function: {name}")
            visible[name] = (path, declaration)

        for path, declaration in self._generic_function_templates.items():
            owner = path[:-1]
            if path[0] != context[0]:
                continue
            if owner == context or (
                len(owner) < len(context) and context[: len(owner)] == owner
            ):
                bind(path[-1], path, declaration)
            elif owner[: len(context)] == context:
                bind(".".join(path[len(context) :]), path, declaration)

        for depth in range(1, len(context) + 1):
            for imported in self._module_imports.get(context[:depth], ()):
                target = imported.path
                for path, declaration in self._generic_function_templates.items():
                    if path[: len(target)] != target:
                        continue
                    if not self._is_generic_function_exported(path):
                        continue
                    if path == target:
                        bind(target[-1], path, declaration)
                        continue
                    if len(target) == 1:
                        qualified = target[0] + "." + ".".join(path[1:])
                    else:
                        qualified = target[-1] + "." + ".".join(path[len(target) :])
                    bind(qualified, path, declaration)
        return visible

    def _is_generic_function_exported(self, path: tuple[str, ...]) -> bool:
        declaration = self._generic_function_templates[path]
        if not declaration.exported:
            return False
        for length in range(2, len(path)):
            module = self._module_infos.get(path[:length])
            if module is None or not module.exported:
                return False
        return True

    def _validate_inline_recursion(self) -> None:
        graph: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
        declarations = {
            path: symbol.declaration
            for path, symbol in self._function_symbols.items()
            if isinstance(symbol.declaration, FunctionDeclaration)
        }
        declarations.update(self._generic_function_templates)

        def calls_in(value):
            if isinstance(value, Call):
                yield value
            if isinstance(value, (tuple, list)):
                for item in value:
                    yield from calls_in(item)
            elif is_dataclass(value):
                for item in fields(value):
                    yield from calls_in(getattr(value, item.name))

        for path, declaration in declarations.items():
            graph[path] = set()
            context = path[:-1]
            visible = self._visible_functions(context)
            generic_visible = self._visible_generic_functions(context)
            for call in calls_in(declaration.body):
                name = self._expression_name(call.callee)
                if name is None:
                    continue
                if call.type_arguments:
                    target = generic_visible.get(name)
                    if target is not None:
                        graph[path].add(target[0])
                else:
                    target = visible.get(name)
                    if target is not None and isinstance(
                        target.declaration, FunctionDeclaration
                    ):
                        graph[path].add(target.path)

        for path, declaration in declarations.items():
            if not declaration.inlined:
                continue
            pending = list(graph.get(path, ()))
            visited: set[tuple[str, ...]] = set()
            while pending:
                target = pending.pop()
                if target == path:
                    raise CodegenError(
                        f"inline function {declaration.name!r} cannot be recursive"
                    )
                if target in visited:
                    continue
                visited.add(target)
                pending.extend(graph.get(target, ()))

    def _load_variable(self, slot: ir.Value, spec: TypeSpec) -> ir.Value:
        if spec.is_volatile:
            value = _VolatileLoad(self.builder.block, slot, align=spec.alignment)
            self.builder._insert(value)
            return value
        value = self.builder.load(slot, align=spec.alignment)
        if spec.is_once:
            value.set_metadata("invariant.load", self.module.add_metadata([]))
        return value

    def _visible_functions(
        self, context: tuple[str, ...]
    ) -> dict[str, _FunctionSymbol]:
        visible: dict[str, _FunctionSymbol] = {}

        def bind(name: str, symbol: _FunctionSymbol) -> None:
            existing = visible.get(name)
            if existing is not None and existing.function is not symbol.function:
                raise CodegenError(f"ambiguous imported or module function: {name}")
            visible[name] = symbol

        for path, symbol in self._function_symbols.items():
            owner = path[:-1]
            if path[0] != context[0]:
                continue
            if owner == context or (
                len(owner) < len(context) and context[: len(owner)] == owner
            ):
                bind(path[-1], symbol)
            elif owner[: len(context)] == context:
                bind(".".join(path[len(context) :]), symbol)

        for scope_depth in range(1, len(context) + 1):
            for declaration in self._module_imports.get(context[:scope_depth], ()):
                target = declaration.path
                if len(target) == 1:
                    for path, symbol in self._function_symbols.items():
                        if path[0] == target[0] and self._is_function_exported(path):
                            bind(target[0] + "." + ".".join(path[1:]), symbol)
                else:
                    for path, symbol in self._function_symbols.items():
                        if path[: len(target)] == target and self._is_function_exported(
                            path
                        ):
                            bind(
                                target[-1] + "." + ".".join(path[len(target) :]), symbol
                            )
                            if path == target:
                                bind(target[-1], symbol)
        return visible

    def _is_function_exported(self, path: tuple[str, ...]) -> bool:
        symbol = self._function_symbols[path]
        if (
            not isinstance(symbol.declaration, FunctionDeclaration)
            or not symbol.declaration.exported
        ):
            return False
        for length in range(2, len(path)):
            module = self._module_infos.get(path[:length])
            if module is None or not module.exported:
                return False
        return True

    def _effective_global_spec(self, declaration: VariableDeclaration) -> TypeSpec:
        spec = declaration.type_spec
        if not spec.is_array or spec.array_size is not None:
            return spec
        initializer = declaration.initializer
        if isinstance(initializer, ArrayLiteral):
            size = len(initializer.elements)
        elif (
            isinstance(initializer, TextLiteral)
            and initializer.token_type == TOKEN_TYPE.STRING
        ):
            size = len(self._decode_text(initializer))
        else:
            raise CodegenError("an unsized array needs a string or array initializer")
        if size <= 0:
            raise CodegenError("an array length must be positive")
        return TypeSpec(
            spec.name,
            spec.pointer_depth,
            size,
            spec.is_array,
            spec.is_const,
            spec.is_volatile,
            spec.alignment,
            spec.function_return,
            spec.function_parameters,
            spec.aggregate_definition,
            spec.is_once,
            spec.generic_arguments,
        )

    def _is_exported_to_other_file(self, path: tuple[str, ...]) -> bool:
        if len(path) < 2 or not self._global_symbols[path].declaration.exported:
            return False
        for length in range(2, len(path)):
            module = self._module_infos.get(path[:length])
            if module is None or not module.exported:
                return False
        return True

    def _visible_variables(
        self, context: tuple[str, ...]
    ) -> dict[str, tuple[ir.Value, ir.Type, bool, TypeSpec]]:
        visible: dict[str, tuple[ir.Value, ir.Type, bool, TypeSpec]] = {}
        root = context[0]

        def bind(name: str, symbol: _GlobalSymbol) -> None:
            value = (
                symbol.pointer,
                symbol.value_type,
                symbol.spec.is_volatile,
                symbol.spec,
            )
            existing = visible.get(name)
            if existing is not None and existing[0] is not symbol.pointer:
                raise CodegenError(f"ambiguous imported or module member: {name}")
            visible[name] = value

        for path, symbol in self._global_symbols.items():
            if path[0] != root:
                continue
            owner = path[:-1]
            if owner == context or (
                len(owner) < len(context) and context[: len(owner)] == owner
            ):
                bind(path[-1], symbol)
            elif owner[: len(context)] == context:
                bind(".".join(path[len(context) :]), symbol)

        ancestors = [context[:depth] for depth in range(1, len(context) + 1)]
        for scope in ancestors:
            for import_declaration in self._module_imports.get(scope, ()):
                imported_root = import_declaration.path[0]
                target_prefix = (imported_root,)
                if imported_root not in self._source_programs:
                    raise CodegenError(
                        f"imported module {imported_root!r} was not loaded"
                    )
                if len(import_declaration.path) == 1:
                    for path, symbol in self._global_symbols.items():
                        if path[0] == imported_root and self._is_exported_to_other_file(
                            path
                        ):
                            alias = imported_root + "." + ".".join(path[1:])
                            bind(alias, symbol)
                    continue

                target_prefix = (*target_prefix, *import_declaration.path[1:])
                target_symbol = self._global_symbols.get(target_prefix)
                if target_symbol is not None:
                    if not self._is_exported_to_other_file(target_prefix):
                        raise CodegenError(
                            f"cannot import private symbol {'.'.join(target_prefix)}"
                        )
                    bind(import_declaration.path[-1], target_symbol)
                    continue

                target_module = self._module_infos.get(target_prefix)
                if target_module is None or not all(
                    self._module_infos.get(
                        target_prefix[:depth], _ModuleInfo((), False)
                    ).exported
                    for depth in range(2, len(target_prefix) + 1)
                ):
                    raise CodegenError(
                        f"imported member {'.'.join(target_prefix)!r} does not exist or is private"
                    )
                for path, symbol in self._global_symbols.items():
                    if path[
                        : len(target_prefix)
                    ] == target_prefix and self._is_exported_to_other_file(path):
                        alias = (
                            target_prefix[-1]
                            + "."
                            + ".".join(path[len(target_prefix) :])
                        )
                        bind(alias, symbol)

        return visible

    def _emit_module_initializers(
        self, module_path: tuple[str, ...], statements: tuple[Statement, ...]
    ) -> None:
        previous_module = self._current_module_path
        self._current_module_path = module_path
        self.variables = self._visible_variables(module_path)
        self.functions = self._visible_functions(module_path)
        self.generic_functions = self._visible_generic_functions(module_path)
        for statement in statements:
            if isinstance(statement, DefineMacro):
                self._emit_module_initializers(
                    module_path, self._define_statements(statement, module_path)
                )
                self.variables = self._visible_variables(module_path)
                self.functions = self._visible_functions(module_path)
                self.generic_functions = self._visible_generic_functions(module_path)
            elif isinstance(statement, MessageMacro):
                self._handle_message_macro(statement, module_path)
            elif isinstance(statement, VariableDeclaration):
                symbol_path = (*module_path, statement.name)
                symbol = self._global_symbols[symbol_path]
                aggregate_info = self._aggregate_info_for_spec(symbol.spec)
                is_record = aggregate_info is not None and aggregate_info.kind in {
                    "struct",
                    "union",
                }
                if symbol_path in self._static_globals or (
                    statement.initializer is None and not is_record
                ):
                    continue
                spec = symbol.spec
                if is_record:
                    self._initialize_aggregate(
                        symbol.pointer, aggregate_info, statement.initializer
                    )
                    continue
                if spec.is_array:
                    self._initialize_array(
                        symbol.pointer, symbol.value_type, spec, statement.initializer
                    )
                    continue
                value = self._emit_for_type(
                    statement.initializer,
                    symbol.value_type,
                    unsigned=spec.name.startswith("u")
                    or spec.name in {"usize", "bool"},
                    expected_name=spec.name,
                )
                if spec.is_volatile:
                    self.builder._insert(
                        _VolatileStore(
                            self.builder.block, value, symbol.pointer, spec.alignment
                        )
                    )
                else:
                    self.builder.store(value, symbol.pointer, align=spec.alignment)
            elif isinstance(statement, (ForeignDeclaration, ExposeDeclaration)):
                continue
            elif isinstance(statement, ModuleDeclaration):
                self._emit_module_initializers(
                    (*module_path, statement.name), statement.statements
                )
                self.variables = self._visible_variables(module_path)
                self.functions = self._visible_functions(module_path)
                self.generic_functions = self._visible_generic_functions(module_path)
        self._current_module_path = previous_module

    def _emit_runtime_statements(
        self, module_path: tuple[str, ...], statements: tuple[Statement, ...]
    ) -> None:
        previous_module = self._current_module_path
        self._current_module_path = module_path
        self._diagnostic_module = module_path[0]
        self.variables = self._visible_variables(module_path)
        self.functions = self._visible_functions(module_path)
        self.generic_functions = self._visible_generic_functions(module_path)
        for statement in statements:
            if isinstance(statement, DefineMacro):
                self._emit_runtime_statements(
                    module_path, self._define_statements(statement, module_path)
                )
                self.variables = self._visible_variables(module_path)
                self.functions = self._visible_functions(module_path)
                self.generic_functions = self._visible_generic_functions(module_path)
            elif isinstance(statement, MessageMacro):
                self._handle_message_macro(statement, module_path)
            elif isinstance(statement, IfStatement):
                self._emit_if(statement)
            elif isinstance(statement, MatchStatement):
                self._emit_match(statement)
            elif isinstance(statement, WhileStatement):
                self._emit_while(statement)
            elif isinstance(statement, ForStatement):
                self._emit_for(statement)
            elif isinstance(statement, LoopStatement):
                self._emit_loop(statement)
            elif isinstance(statement, BreakStatement):
                self._emit_loop_control(statement, is_break=True)
            elif isinstance(statement, ContinueStatement):
                self._emit_loop_control(statement, is_break=False)
            elif isinstance(statement, BlockStatement):
                self._emit_block(statement.block)
            elif isinstance(statement, Assignment):
                self._emit_assignment(statement)
            elif isinstance(statement, FunctionDeclaration):
                continue
            elif isinstance(statement, (ForeignDeclaration, ExposeDeclaration)):
                continue
            elif isinstance(statement, ModuleDeclaration):
                self._emit_runtime_statements(
                    (*module_path, statement.name), statement.statements
                )
                self.variables = self._visible_variables(module_path)
                self.functions = self._visible_functions(module_path)
                self.generic_functions = self._visible_generic_functions(module_path)
            elif isinstance(
                statement,
                (
                    ImportDeclaration,
                    VariableDeclaration,
                    ForeignDeclaration,
                    ExposeDeclaration,
                    FunctionDeclaration,
                ),
            ):
                continue
        self._current_module_path = previous_module

    def _constant_initializer(
        self, expression: Expression | None, value_type: ir.Type, spec: TypeSpec
    ) -> ir.Constant | None:
        if isinstance(expression, MetaValue):
            if expression.name == "env":
                if expression.value_argument is None:
                    raise CodegenError("$env requires a string key")
                key = self._decode_text(expression.value_argument).decode("utf-8")
                env_spec, env_expression = self._environment_binding(key)
                if self._type_name(env_spec) != self._type_name(spec):
                    raise CodegenError(
                        f"$env({key!r}) has type {self._type_name(env_spec)}, "
                        f"expected {self._type_name(spec)}"
                    )
                return self._constant_initializer(env_expression, value_type, spec)
            value = self._meta_value(expression)
            if isinstance(value, bool) and spec.name == "bool":
                return ir.Constant(value_type, int(value))
            if isinstance(value, int) and isinstance(value_type, ir.IntType):
                return self._integer_constant(
                    value,
                    value_type,
                    spec.name.startswith("u") or spec.name == "usize",
                    str(value),
                )
            if isinstance(value, str) and isinstance(value_type, ir.PointerType):
                return self._constant_string_pointer(value)
            if isinstance(value, str) and isinstance(value_type, ir.ArrayType):
                raw = value.encode("utf-8")
                if len(raw) != value_type.count or not isinstance(
                    value_type.element, ir.IntType
                ):
                    raise CodegenError("string length does not match the array length")
                return ir.Constant(
                    value_type,
                    [ir.Constant(value_type.element, byte) for byte in raw],
                )
            return None
        if (
            isinstance(expression, Cast)
            and isinstance(value_type, ir.IntType)
            and value_type.width > 1
            and self._type_name(expression.target) == self._type_name(spec)
        ):
            integer = self._integer_constant_expression_value(expression.operand)
            if integer is not None:
                return ir.Constant(value_type, integer % (1 << value_type.width))
        aggregate_info = self._aggregate_info_for_type(value_type)
        if aggregate_info is not None:
            if aggregate_info.kind == "union":
                return ir.Constant(value_type, None) if expression is None else None
            if isinstance(expression, StructLiteral):
                if expression.type_name and expression.type_name != aggregate_info.name:
                    raise CodegenError(
                        f"cannot initialize {aggregate_info.name!r} with {expression.type_name!r}"
                    )
                expressions = expression.values
            elif isinstance(expression, ArrayLiteral):
                expressions = expression.elements
            elif expression is None:
                expressions = ()
            else:
                return None
            if len(expressions) > len(aggregate_info.fields):
                raise CodegenError(
                    f"too many values for struct {aggregate_info.name!r}"
                )
            values: list[ir.Constant] = []
            for index, (field, field_type) in enumerate(aggregate_info.fields):
                field_expression = (
                    expressions[index]
                    if index < len(expressions)
                    else field.initializer
                )
                if field_expression is None:
                    values.append(ir.Constant(field_type, None))
                    continue
                constant = self._constant_initializer(
                    field_expression, field_type, field.type_spec
                )
                if constant is None:
                    return None
                values.append(constant)
            return ir.Constant(value_type, values)
        if expression is None:
            return ir.Constant(value_type, None)
        enum_name = self._expression_name(expression)
        if enum_name in self._enum_values:
            constant, _ = self._enum_values[enum_name]
            return constant if constant.type == value_type else None
        if isinstance(expression, NumberLiteral):
            if isinstance(value_type, (ir.FloatType, ir.DoubleType)):
                if expression.token_type == TOKEN_TYPE.FLOAT:
                    return ir.Constant(value_type, float(expression.value))
                return None
            integer = self._integer_literal_value(expression)
            if integer is not None and isinstance(value_type, ir.IntType):
                if spec.name == "bool":
                    return None
                return self._integer_constant(
                    integer,
                    value_type,
                    spec.name.startswith("u") or spec.name == "usize",
                    expression.value,
                )
        if isinstance(expression, UnaryOperation) and isinstance(
            expression.operand, NumberLiteral
        ):
            integer = self._integer_literal_value(expression.operand)
            if integer is not None and isinstance(value_type, ir.IntType):
                if expression.operator == TOKEN_TYPE.MINUS:
                    integer = -integer
                elif expression.operator != TOKEN_TYPE.PLUS:
                    return None
                return self._integer_constant(
                    integer,
                    value_type,
                    spec.name.startswith("u") or spec.name == "usize",
                    str(integer),
                )
            if (
                expression.operator in {TOKEN_TYPE.PLUS, TOKEN_TYPE.MINUS}
                and expression.operand.token_type == TOKEN_TYPE.FLOAT
            ):
                if isinstance(value_type, (ir.FloatType, ir.DoubleType)):
                    value = float(expression.operand.value)
                    return ir.Constant(
                        value_type,
                        -value if expression.operator == TOKEN_TYPE.MINUS else value,
                    )
        if isinstance(expression, BooleanLiteral) and spec.name == "bool":
            return ir.Constant(value_type, int(expression.value))
        if isinstance(expression, NullLiteral) and isinstance(
            value_type, ir.PointerType
        ):
            return ir.Constant(value_type, None)
        if (
            isinstance(expression, TextLiteral)
            and expression.token_type == TOKEN_TYPE.CHARACTER
        ):
            raw = self._decode_text(expression)
            if len(raw) == 1 and isinstance(value_type, ir.IntType):
                return ir.Constant(value_type, raw[0])
        if (
            isinstance(expression, TextLiteral)
            and expression.token_type == TOKEN_TYPE.STRING
        ):
            if isinstance(value_type, ir.PointerType) and isinstance(
                value_type.pointee, ir.IntType
            ):
                return self._constant_string_pointer(self._decode_text(expression))
            if isinstance(value_type, ir.ArrayType) and isinstance(
                value_type.element, ir.IntType
            ):
                raw = self._decode_text(expression)
                if len(raw) != value_type.count:
                    raise CodegenError("string length does not match the array length")
                return ir.Constant(
                    value_type, [ir.Constant(value_type.element, byte) for byte in raw]
                )
        if isinstance(expression, ArrayLiteral) and isinstance(
            value_type, ir.ArrayType
        ):
            if len(expression.elements) != value_type.count:
                raise CodegenError("array initializer has the wrong number of elements")
            values = [
                self._constant_initializer(item, value_type.element, spec)
                for item in expression.elements
            ]
            if all(value is not None for value in values):
                return ir.Constant(value_type, values)
        return None

    def _emit_statements(self, statements: tuple[Statement, ...]) -> None:
        self._scopes.append(set())
        try:
            for statement in statements:
                if self.builder.block.is_terminated:
                    break
                try:
                    self._emit_statement(statement)
                except CodegenError as error:
                    if error.source_path is not None:
                        raise
                    program = self._source_programs.get(self._diagnostic_module)
                    positions = program.source_positions if program else None
                    position = positions.get(id(statement)) if positions else None
                    if (
                        program is None
                        or program.source_path is None
                        or program.source_text is None
                        or position is None
                    ):
                        raise
                    line = program.source_text.count("\n", 0, position) + 1
                    line_start = program.source_text.rfind("\n", 0, position) + 1
                    column = position - line_start + 1
                    source_lines = program.source_text.splitlines()
                    source_line = (
                        source_lines[line - 1] if line <= len(source_lines) else ""
                    )
                    raise CodegenError(
                        error.message,
                        program.source_path,
                        line,
                        column,
                        source_line,
                    ) from error
        finally:
            self._scopes.pop()

    def _emit_statement(self, statement: Statement) -> None:
        if isinstance(statement, VariableDeclaration):
            if statement.exported:
                raise CodegenError("export is only valid for module-level declarations")
            self._emit_declaration(statement)
        elif isinstance(statement, IfStatement):
            self._emit_if(statement)
        elif isinstance(statement, MatchStatement):
            self._emit_match(statement)
        elif isinstance(statement, WhileStatement):
            self._emit_while(statement)
        elif isinstance(statement, ForStatement):
            self._emit_for(statement)
        elif isinstance(statement, LoopStatement):
            self._emit_loop(statement)
        elif isinstance(statement, BreakStatement):
            self._emit_loop_control(statement, is_break=True)
        elif isinstance(statement, ContinueStatement):
            self._emit_loop_control(statement, is_break=False)
        elif isinstance(statement, RawStatement):
            self._emit_raw(statement)
        elif isinstance(statement, DefineMacro):
            self._emit_block(
                Block(self._define_statements(statement, self._current_module_path))
            )
        elif isinstance(statement, MessageMacro):
            self._handle_message_macro(statement, self._current_module_path)
        elif isinstance(statement, OperatorDirective):
            raise CodegenError("arithmetic directives are only valid at module scope")
        elif isinstance(statement, BlockStatement):
            self._emit_block(statement.block)
        elif isinstance(statement, Assignment):
            self._emit_assignment(statement)
        elif isinstance(statement, ReturnStatement):
            self._emit_return(statement)
        elif isinstance(statement, ExpressionStatement):
            if isinstance(statement.expression, Call):
                self._emit_call(statement.expression, allow_void=True)
            else:
                self._emit_expression(statement.expression)
        else:
            raise CodegenError(f"unsupported statement: {type(statement).__name__}")

    def _emit_raw(self, statement: RawStatement) -> None:
        templates: list[str] = []
        outputs: list[tuple[ir.Value, ir.Type, bool, TypeSpec, str]] = []
        inputs: list[tuple[ir.Value, ir.Type | None, str | None]] = []
        clobbers: list[str] = []
        phase = 0

        for entry in statement.entries:
            try:
                template = self._decode_text(entry.template).decode("utf-8")
                constraint = self._decode_text(entry.constraint).decode("utf-8")
            except UnicodeDecodeError as error:
                raise CodegenError(
                    "inline assembly templates and constraints must be valid UTF-8"
                ) from error
            if not constraint:
                raise CodegenError("an inline assembly constraint cannot be empty")
            if "," in constraint:
                raise CodegenError(
                    "each raw entry must contain exactly one LLVM constraint"
                )
            if constraint.startswith("+"):
                raise CodegenError(
                    "LLVM inline assembly does not support '+' constraints; "
                    "use an output and a tied numeric input constraint"
                )

            templates.append(template)
            if constraint.startswith("~"):
                phase = 2
                if entry.value is not None:
                    raise CodegenError("a clobber constraint cannot have a value")
                clobbers.append(constraint)
                continue

            if constraint.startswith("="):
                if phase != 0:
                    raise CodegenError(
                        "raw output constraints must appear before inputs and clobbers"
                    )
                if entry.value is None:
                    raise CodegenError("an output constraint needs a destination")
                if constraint.startswith("=*"):
                    raise CodegenError(
                        "indirect inline assembly outputs are not supported; "
                        "use an ordinary output constraint"
                    )
                lvalue = self._resolve_lvalue(entry.value)
                if lvalue is None:
                    raise CodegenError(
                        "an inline assembly output must target a variable, field, "
                        "or dereferenced pointer"
                    )
                slot, value_type, is_volatile, spec = lvalue
                if spec.is_const:
                    raise CodegenError(
                        "cannot write inline assembly output to a const value"
                    )
                if isinstance(value_type, (ir.ArrayType, ir.FunctionType, ir.VoidType)):
                    raise CodegenError(
                        f"unsupported inline assembly output type: {value_type}"
                    )
                outputs.append((slot, value_type, is_volatile, spec, constraint))
                continue

            if phase == 2:
                raise CodegenError("raw input constraints must appear before clobbers")
            phase = 1
            if entry.value is None:
                raise CodegenError("an input constraint needs a value")
            expected_type = None
            expected_name = None
            if constraint.isdecimal():
                output_index = int(constraint)
                if output_index >= len(outputs):
                    raise CodegenError(
                        f"tied input constraint {constraint!r} has no preceding output"
                    )
                expected_type = outputs[output_index][1]
                expected_name = self._type_name(outputs[output_index][3])
            value, _ = self._emit_expression(
                entry.value,
                expected_type=expected_type,
                expected_name=expected_name,
            )
            inputs.append((value, expected_type, constraint))

        constraints = [output[4] for output in outputs]
        constraints.extend(item[2] for item in inputs)
        constraints.extend(clobbers)
        output_types = [output[1] for output in outputs]
        if not output_types:
            return_type: ir.Type = ir.VoidType()
        elif len(output_types) == 1:
            return_type = output_types[0]
        else:
            return_type = ir.LiteralStructType(output_types)
        function_type = ir.FunctionType(
            return_type, [value.type for value, _, _ in inputs]
        )
        result = self.builder.asm(
            function_type,
            "\n".join(templates),
            ",".join(constraints),
            [value for value, _, _ in inputs],
            side_effect=True,
        )

        if len(outputs) == 1:
            output_values = [result]
        elif outputs:
            output_values = [
                self.builder.extract_value(result, index)
                for index in range(len(outputs))
            ]
        else:
            output_values = []
        for output, value in zip(outputs, output_values):
            slot, _, is_volatile, spec, _ = output
            if is_volatile:
                self.builder._insert(
                    _VolatileStore(self.builder.block, value, slot, spec.alignment)
                )
            else:
                self.builder.store(value, slot, align=spec.alignment)

    def _emit_return(self, statement: ReturnStatement) -> None:
        return_spec = self._current_return_type
        if return_spec is None:
            raise CodegenError("return can only be used inside a function")
        is_void = return_spec.name == "void" and return_spec.pointer_depth == 0
        if statement.value is None:
            if not is_void:
                raise CodegenError("a non-void function must return a value")
            self.builder.ret_void()
            return
        if is_void:
            raise CodegenError("a void function cannot return a value")
        self.builder.ret(
            self._emit_for_type(
                statement.value,
                self._value_type(return_spec),
                unsigned=return_spec.name.startswith("u")
                or return_spec.name in {"usize", "bool"},
                expected_name=self._type_name(return_spec),
            )
        )

    def _emit_block(self, block: Block) -> None:
        previous_variables = self.variables.copy()
        try:
            self._emit_statements(block.statements)
        finally:
            self.variables = previous_variables

    def _emit_if(self, statement: IfStatement) -> None:
        function = self.builder.function
        merge_block = function.append_basic_block("if.end")
        condition_block = self.builder.block
        all_branches_terminate = True

        for index, (condition, body) in enumerate(statement.branches):
            self.builder.position_at_end(condition_block)
            info = self._infer_expression_type(condition)
            if info is None or info[0] != ir.IntType(1) or info[1] != "bool":
                raise CodegenError("if conditions must evaluate to bool")
            condition_value, _ = self._emit_expression(condition)
            body_block = function.append_basic_block("if.then")
            has_following = (
                index + 1 < len(statement.branches) or statement.else_block is not None
            )
            next_block = (
                function.append_basic_block("if.next") if has_following else merge_block
            )
            self.builder.cbranch(condition_value, body_block, next_block)

            self.builder.position_at_end(body_block)
            self._emit_block(body)
            branch_terminated = self.builder.block.is_terminated
            if not branch_terminated:
                self.builder.branch(merge_block)
                all_branches_terminate = False
            condition_block = next_block

        if statement.else_block is not None:
            self.builder.position_at_end(condition_block)
            self._emit_block(statement.else_block)
            else_terminated = self.builder.block.is_terminated
            if not else_terminated:
                self.builder.branch(merge_block)
                all_branches_terminate = False

        self.builder.position_at_end(merge_block)
        if statement.else_block is not None and all_branches_terminate:
            self.builder.unreachable()

    def _emit_match(self, statement: MatchStatement) -> None:
        value_info = self._infer_expression_type(statement.value)
        if value_info is None:
            raise CodegenError("match value must have a known type")
        value_type, value_name = value_info
        if not isinstance(
            value_type,
            (ir.IntType, ir.FloatType, ir.DoubleType, ir.PointerType),
        ):
            raise CodegenError(
                "match value must be an integer, float, bool, or pointer"
            )

        unsigned = bool(
            value_name and (value_name.startswith("u") or value_name == "usize")
        )
        value, _ = self._emit_expression(
            statement.value, value_type, value_name, unsigned
        )

        function = self.builder.function
        merge_block = function.append_basic_block("match.end")
        condition_block = self.builder.block
        all_branches_terminate = True

        for index, (case_expression, body) in enumerate(statement.cases):
            self.builder.position_at_end(condition_block)
            case_info = self._infer_expression_type(case_expression)
            if case_info is not None:
                case_type, case_name = case_info
                null_pointer_case = isinstance(
                    case_expression, NullLiteral
                ) and isinstance(value_type, ir.PointerType)
                if not null_pointer_case and (
                    case_type != value_type or case_name != value_name
                ):
                    raise CodegenError(
                        f"match case type {case_name or case_type} does not match "
                        f"match value type {value_name or value_type}"
                    )

            case_value, _ = self._emit_expression(
                case_expression, value_type, value_name, unsigned
            )
            if isinstance(value_type, (ir.FloatType, ir.DoubleType)):
                matches = self.builder.fcmp_ordered("==", value, case_value)
            else:
                matches = self.builder.icmp_unsigned("==", value, case_value)

            has_following = (
                index + 1 < len(statement.cases)
                or bool(statement.else_if_branches)
                or statement.else_block is not None
            )
            case_block = function.append_basic_block("match.case")
            next_block = (
                function.append_basic_block("match.next")
                if has_following
                else merge_block
            )
            self.builder.cbranch(matches, case_block, next_block)

            self.builder.position_at_end(case_block)
            self._emit_block(body)
            if not self.builder.block.is_terminated:
                self.builder.branch(merge_block)
                all_branches_terminate = False
            condition_block = next_block

        for index, (condition, body) in enumerate(statement.else_if_branches):
            self.builder.position_at_end(condition_block)
            condition_info = self._infer_expression_type(condition)
            if (
                condition_info is None
                or condition_info[0] != ir.IntType(1)
                or condition_info[1] != "bool"
            ):
                raise CodegenError("match else-if conditions must evaluate to bool")
            condition_value, _ = self._emit_expression(condition)
            has_following = (
                index + 1 < len(statement.else_if_branches)
                or statement.else_block is not None
            )
            body_block = function.append_basic_block("match.else_if")
            next_block = (
                function.append_basic_block("match.next")
                if has_following
                else merge_block
            )
            self.builder.cbranch(condition_value, body_block, next_block)

            self.builder.position_at_end(body_block)
            self._emit_block(body)
            if not self.builder.block.is_terminated:
                self.builder.branch(merge_block)
                all_branches_terminate = False
            condition_block = next_block

        if statement.else_block is not None:
            self.builder.position_at_end(condition_block)
            self._emit_block(statement.else_block)
            if not self.builder.block.is_terminated:
                self.builder.branch(merge_block)
                all_branches_terminate = False
        else:
            all_branches_terminate = False

        self.builder.position_at_end(merge_block)
        if statement.else_block is not None and all_branches_terminate:
            self.builder.unreachable()

    def _emit_while(self, statement: WhileStatement) -> None:
        function = self.builder.function
        condition_block = function.append_basic_block("while.cond")
        body_block = function.append_basic_block("while.body")
        end_block = function.append_basic_block("while.end")
        if not self.builder.block.is_terminated:
            self.builder.branch(condition_block)

        self.builder.position_at_end(condition_block)
        info = self._infer_expression_type(statement.condition)
        if info is None or info[0] != ir.IntType(1) or info[1] != "bool":
            raise CodegenError("while conditions must evaluate to bool")
        condition, _ = self._emit_expression(statement.condition)
        self.builder.cbranch(condition, body_block, end_block)

        self._loop_targets.append((condition_block, end_block))
        try:
            self.builder.position_at_end(body_block)
            self._emit_block(statement.body)
            if not self.builder.block.is_terminated:
                self.builder.branch(condition_block)
        finally:
            self._loop_targets.pop()
        self.builder.position_at_end(end_block)

    def _emit_loop(self, statement: LoopStatement) -> None:
        function = self.builder.function
        body_block = function.append_basic_block("loop.body")
        end_block = function.append_basic_block("loop.end")
        if not self.builder.block.is_terminated:
            self.builder.branch(body_block)

        self._loop_targets.append((body_block, end_block))
        try:
            self.builder.position_at_end(body_block)
            self._emit_block(statement.body)
            if not self.builder.block.is_terminated:
                self.builder.branch(body_block)
        finally:
            self._loop_targets.pop()
        self.builder.position_at_end(end_block)

    def _emit_for(self, statement: ForStatement) -> None:
        previous_variables = self.variables.copy()
        self._scopes.append(set())
        try:
            if statement.initializer.exported:
                raise CodegenError("export is only valid for module-level declarations")
            self._emit_declaration(statement.initializer)

            function = self.builder.function
            condition_block = function.append_basic_block("for.cond")
            body_block = function.append_basic_block("for.body")
            step_block = function.append_basic_block("for.step")
            end_block = function.append_basic_block("for.end")
            if not self.builder.block.is_terminated:
                self.builder.branch(condition_block)

            self.builder.position_at_end(condition_block)
            info = self._infer_expression_type(statement.condition)
            if info is None or info[0] != ir.IntType(1) or info[1] != "bool":
                raise CodegenError("for conditions must evaluate to bool")
            condition, _ = self._emit_expression(statement.condition)
            self.builder.cbranch(condition, body_block, end_block)

            self._loop_targets.append((step_block, end_block))
            try:
                self.builder.position_at_end(body_block)
                previous_body_variables = self.variables.copy()
                try:
                    self._emit_statements((statement.body,))
                finally:
                    self.variables = previous_body_variables
                if not self.builder.block.is_terminated:
                    self.builder.branch(step_block)

                self.builder.position_at_end(step_block)
                self._emit_assignment(statement.increment)
                if not self.builder.block.is_terminated:
                    self.builder.branch(condition_block)
            finally:
                self._loop_targets.pop()
            self.builder.position_at_end(end_block)
        finally:
            self._scopes.pop()
            self.variables = previous_variables

    def _emit_assignment(self, assignment: Assignment) -> None:
        target = assignment.target
        if isinstance(target, str):
            target = Identifier(target)
        lvalue = self._resolve_lvalue(target)
        if lvalue is None:
            raise CodegenError(
                f"unknown assignment target: {self._expression_name(target)}"
            )
        slot, value_type, is_volatile, spec = lvalue
        if spec.is_const:
            raise CodegenError(
                f"cannot assign to const variable {self._expression_name(target)!r}"
            )
        if isinstance(value_type, ir.ArrayType):
            raise CodegenError("cannot assign to an array")

        unsigned = spec.name.startswith("u") or spec.name in {"usize", "bool"}
        if assignment.operator == TOKEN_TYPE.EQUAL:
            value = self._emit_for_type(
                assignment.value,
                value_type,
                unsigned=unsigned,
                expected_name=self._type_name(spec),
            )
        else:
            operator_map = {
                TOKEN_TYPE.PLUS_EQUAL: TOKEN_TYPE.PLUS,
                TOKEN_TYPE.MINUS_EQUAL: TOKEN_TYPE.MINUS,
                TOKEN_TYPE.ASTERISK_EQUAL: TOKEN_TYPE.ASTERISK,
                TOKEN_TYPE.SLASH_EQUAL: TOKEN_TYPE.SLASH,
            }
            operator = operator_map.get(assignment.operator)
            if operator is None:
                raise CodegenError(
                    f"unsupported assignment operator: {assignment.operator.value}"
                )
            binary = BinaryOperation(target, operator, assignment.value)
            directive = self._operator_directive_for(binary)
            if directive is not None:
                value, _ = self._emit_operator_directive(
                    binary, directive, value_type, self._type_name(spec)
                )
            else:
                left = self._load_variable(slot, spec)
                right = self._emit_for_type(
                    assignment.value,
                    value_type,
                    unsigned=unsigned,
                    expected_name=self._type_name(spec),
                )
                if isinstance(value_type, (ir.FloatType, ir.DoubleType)):
                    operations = {
                        TOKEN_TYPE.PLUS: self.builder.fadd,
                        TOKEN_TYPE.MINUS: self.builder.fsub,
                        TOKEN_TYPE.ASTERISK: self.builder.fmul,
                        TOKEN_TYPE.SLASH: self.builder.fdiv,
                    }
                elif isinstance(value_type, ir.IntType):
                    operations = {
                        TOKEN_TYPE.PLUS: self.builder.add,
                        TOKEN_TYPE.MINUS: self.builder.sub,
                        TOKEN_TYPE.ASTERISK: self.builder.mul,
                        TOKEN_TYPE.SLASH: (
                            self.builder.udiv if unsigned else self.builder.sdiv
                        ),
                    }
                else:
                    raise CodegenError(
                        "compound assignment requires a numeric variable or matching directive"
                    )
                value = operations[operator](left, right)

        if is_volatile:
            self.builder._insert(
                _VolatileStore(self.builder.block, value, slot, spec.alignment)
            )
        else:
            self.builder.store(value, slot, align=spec.alignment)

    def _resolve_lvalue(
        self, expression: Expression
    ) -> tuple[ir.Value, ir.Type, bool, TypeSpec] | None:
        if isinstance(expression, Identifier):
            return self.variables.get(expression.name)
        if (
            isinstance(expression, UnaryOperation)
            and expression.operator == TOKEN_TYPE.ASTERISK
        ):
            pointer_info = self._infer_expression_type(expression.operand)
            pointer, _ = self._emit_expression(expression.operand)
            if not isinstance(pointer.type, ir.PointerType):
                raise CodegenError("cannot dereference a non-pointer value")
            if isinstance(pointer.type.pointee, ir.FunctionType):
                raise CodegenError(
                    "a function pointer cannot be used as a data reference"
                )

            pointer_spec = self._expression_spec(expression.operand)
            if pointer_spec is not None and pointer_spec.pointer_depth > 0:
                pointee_spec = TypeSpec(
                    pointer_spec.name,
                    pointer_spec.pointer_depth - 1,
                    None,
                    False,
                    False,
                    False,
                    None,
                    pointer_spec.function_return,
                    pointer_spec.function_parameters,
                    pointer_spec.aggregate_definition,
                    False,
                    pointer_spec.generic_arguments,
                )
            else:
                pointer_name = pointer_info[1] if pointer_info is not None else None
                pointer_depth = (
                    len(pointer_name) - len(pointer_name.rstrip("*"))
                    if pointer_name
                    else 0
                )
                if pointer_depth == 0:
                    raise CodegenError("cannot determine the dereferenced value type")
                pointee_spec = TypeSpec(
                    pointer_name[:-pointer_depth], pointer_depth - 1
                )
            return pointer, pointer.type.pointee, False, pointee_spec
        if not isinstance(expression, MemberAccess):
            return None

        parent = self._resolve_lvalue(expression.value)
        if parent is not None:
            parent_slot, _, _, parent_spec = parent
            aggregate_info = self._aggregate_info_for_spec(parent_spec)
            if (
                aggregate_info is not None
                and aggregate_info.kind in {"struct", "union"}
                and parent_spec.pointer_depth == 0
            ):
                for index, (field, field_type) in enumerate(aggregate_info.fields):
                    if field.name != expression.member:
                        continue
                    if aggregate_info.kind == "struct":
                        field_slot = self.builder.gep(
                            parent_slot,
                            [
                                ir.Constant(ir.IntType(32), 0),
                                ir.Constant(ir.IntType(32), index),
                            ],
                            inbounds=True,
                        )
                    else:
                        field_slot = self.builder.bitcast(
                            parent_slot, field_type.as_pointer()
                        )
                    return (
                        field_slot,
                        field_type,
                        field.type_spec.is_volatile,
                        field.type_spec,
                    )
                raise CodegenError(
                    f"type {aggregate_info.name!r} has no field {expression.member!r}"
                )

        full_name = self._expression_name(expression)
        return self.variables.get(full_name) if full_name is not None else None

    def _emit_loop_control(
        self, statement: BreakStatement | ContinueStatement, is_break: bool
    ) -> None:
        if not self._loop_targets:
            keyword = "break" if is_break else "continue"
            raise CodegenError(f"'{keyword}' can only be used inside a loop")
        continue_block, break_block = self._loop_targets[-1]
        self.builder.branch(break_block if is_break else continue_block)

    def _emit_declaration(self, declaration: VariableDeclaration) -> None:
        spec = declaration.type_spec
        if not self._scopes:
            self._scopes.append(set())
        if declaration.name in self._scopes[-1]:
            raise CodegenError(f"duplicate variable: {declaration.name}")
        if spec.name == "void" and spec.pointer_depth == 0:
            raise CodegenError("a variable cannot have type void")
        if spec.is_const and declaration.initializer is None:
            raise CodegenError(
                f"const variable {declaration.name!r} needs an initializer"
            )

        if spec.is_array and spec.array_size is None:
            if isinstance(declaration.initializer, ArrayLiteral):
                spec = TypeSpec(
                    spec.name,
                    spec.pointer_depth,
                    len(declaration.initializer.elements),
                    True,
                    spec.is_const,
                    spec.is_volatile,
                    spec.alignment,
                    spec.function_return,
                    spec.function_parameters,
                    spec.aggregate_definition,
                    spec.is_once,
                    spec.generic_arguments,
                )
            elif (
                isinstance(declaration.initializer, TextLiteral)
                and declaration.initializer.token_type == TOKEN_TYPE.STRING
            ):
                spec = TypeSpec(
                    spec.name,
                    spec.pointer_depth,
                    len(self._decode_text(declaration.initializer)),
                    True,
                    spec.is_const,
                    spec.is_volatile,
                    spec.alignment,
                    spec.function_return,
                    spec.function_parameters,
                    spec.aggregate_definition,
                    spec.is_once,
                    spec.generic_arguments,
                )
            else:
                raise CodegenError(
                    "an unsized array needs a string or array initializer"
                )

        value_type = self._value_type(spec)
        slot = self.builder.alloca(value_type, name=declaration.name)
        if spec.alignment is not None:
            slot.align = spec.alignment
        self.variables[declaration.name] = (slot, value_type, spec.is_volatile, spec)
        self._scopes[-1].add(declaration.name)

        initializer = declaration.initializer
        aggregate_info = self._aggregate_info_for_spec(spec)
        if (
            aggregate_info is not None
            and aggregate_info.kind in {"struct", "union"}
            and not spec.pointer_depth
            and not spec.is_array
        ):
            self._initialize_aggregate(slot, aggregate_info, initializer)
            return
        if initializer is None:
            return
        if spec.is_array:
            if isinstance(initializer, Cast):
                value, _ = self._emit_expression(initializer)
                if value.type != value_type:
                    raise CodegenError(
                        f"cast produced {value.type}; expected {value_type}"
                    )
                self.builder.store(value, slot, align=spec.alignment)
            else:
                self._initialize_array(slot, value_type, spec, initializer)
            return
        value = self._emit_for_type(
            initializer,
            value_type,
            unsigned=spec.name.startswith("u") or spec.name in {"usize", "bool"},
            expected_name=spec.name,
        )
        if spec.is_volatile:
            self.builder._insert(
                _VolatileStore(self.builder.block, value, slot, spec.alignment)
            )
        else:
            self.builder.store(value, slot, align=spec.alignment)

    def _initialize_array(
        self,
        slot: ir.Value,
        array_type: ir.ArrayType,
        spec: TypeSpec,
        initializer: Expression,
    ) -> None:
        if (
            isinstance(initializer, TextLiteral)
            and initializer.token_type == TOKEN_TYPE.STRING
        ):
            raw = self._decode_text(initializer)
            values: tuple[Expression, ...] = tuple(
                NumberLiteral(str(byte), TOKEN_TYPE.INTEGER) for byte in raw
            )
        elif isinstance(initializer, ArrayLiteral):
            values = initializer.elements
        else:
            raise CodegenError(
                "array initializer must be a string or brace-enclosed list"
            )
        if len(values) != array_type.count:
            raise CodegenError(
                f"array {array_type.count} elements long cannot be initialized with {len(values)} elements"
            )
        element_type = array_type.element
        for index, expression in enumerate(values):
            address = self.builder.gep(
                slot,
                [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), index)],
                inbounds=True,
            )
            value = self._emit_for_type(
                expression,
                element_type,
                unsigned=spec.name.startswith("u") or spec.name in {"usize", "bool"},
                expected_name=spec.name,
            )
            if spec.is_volatile:
                self.builder._insert(_VolatileStore(self.builder.block, value, address))
            else:
                self.builder.store(value, address)

    def _initialize_aggregate(
        self,
        slot: ir.Value,
        info: _AggregateInfo,
        initializer: Expression | None,
    ) -> None:
        if initializer is None:
            values: tuple[Expression, ...] = ()
        elif isinstance(initializer, StructLiteral):
            generic_name = info.name.split("<", 1)[0]
            if initializer.type_name and initializer.type_name not in {
                info.name,
                generic_name,
            }:
                raise CodegenError(
                    f"cannot initialize {info.name!r} with {initializer.type_name!r}"
                )
            if (
                initializer.type_arguments
                and initializer.type_arguments != info.generic_arguments
            ):
                raise CodegenError(
                    f"cannot initialize {info.name!r} with a different generic variant"
                )
            values = initializer.values
        elif isinstance(initializer, ArrayLiteral):
            values = initializer.elements
        else:
            value, _ = self._emit_expression(initializer)
            if value.type != info.llvm_type:
                raise CodegenError(
                    f"cannot initialize aggregate {info.name!r} with {value.type}"
                )
            self.builder.store(value, slot)
            return

        self.builder.store(ir.Constant(info.llvm_type, None), slot)
        if info.kind == "union":
            if len(values) > 1:
                raise CodegenError("a union initializer accepts at most one value")
            field, field_type = info.fields[0]
            field_expression = values[0] if values else field.initializer
            if field_expression is None:
                return
            field_slot = self.builder.bitcast(slot, field_type.as_pointer())
            self._initialize_aggregate_field(
                field_slot, field, field_type, field_expression
            )
            return

        if len(values) > len(info.fields):
            raise CodegenError(f"too many values for struct {info.name!r}")
        for index, (field, field_type) in enumerate(info.fields):
            field_expression = (
                values[index] if index < len(values) else field.initializer
            )
            field_slot = self.builder.gep(
                slot,
                [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), index)],
                inbounds=True,
            )
            self._initialize_aggregate_field(
                field_slot, field, field_type, field_expression
            )

    def _initialize_aggregate_field(
        self,
        slot: ir.Value,
        field: VariableDeclaration,
        value_type: ir.Type,
        expression: Expression | None,
    ) -> None:
        nested = self._aggregate_info_for_spec(field.type_spec)
        if (
            nested is not None
            and nested.kind in {"struct", "union"}
            and not field.type_spec.pointer_depth
            and not field.type_spec.is_array
        ):
            self._initialize_aggregate(slot, nested, expression)
            return
        if expression is None:
            return
        if isinstance(value_type, ir.ArrayType):
            self._initialize_array(slot, value_type, field.type_spec, expression)
            return
        value = self._emit_for_type(
            expression,
            value_type,
            unsigned=field.type_spec.name.startswith("u")
            or field.type_spec.name in {"usize", "bool"},
            expected_name=self._type_name(field.type_spec),
        )
        if field.type_spec.is_volatile:
            self.builder._insert(
                _VolatileStore(
                    self.builder.block, value, slot, field.type_spec.alignment
                )
            )
        else:
            self.builder.store(value, slot, align=field.type_spec.alignment)

    def _aggregate_info_for_spec(self, spec: TypeSpec) -> _AggregateInfo | None:
        if spec.aggregate_definition is not None:
            return self._inline_aggregate_info(spec.aggregate_definition)
        info = self._aggregate_infos.get(spec.name)
        if info is None:
            return None
        if info.generic_parameters:
            return self._instantiate_generic_aggregate(info, spec.generic_arguments)
        if spec.generic_arguments:
            raise CodegenError(f"type {spec.name!r} is not generic")
        return info

    def _instantiate_generic_aggregate(
        self, template: _AggregateInfo, arguments: tuple[TypeSpec, ...]
    ) -> _AggregateInfo:
        if len(arguments) != len(template.generic_parameters):
            raise CodegenError(
                f"generic type {template.name!r} expects "
                f"{len(template.generic_parameters)} type argument(s), got {len(arguments)}"
            )
        key = (template.path, arguments)
        existing = self._generic_aggregate_variants.get(key)
        if existing is not None:
            return existing
        mapping = dict(zip(template.generic_parameters, arguments))
        definition = self._substitute_generic(template.definition, mapping)
        variant_types = tuple(self._type_key(arg) for arg in arguments)
        variant_name = f"{template.name}<{','.join(variant_types)}>"
        variant_path = (*template.path, "variant", *variant_types)
        if isinstance(definition, StructDeclaration):
            definition = replace(definition, name=variant_name, generic_parameters=())
        elif isinstance(definition, UnionDeclaration):
            definition = replace(definition, name=variant_name, generic_parameters=())
        llvm_type = self.module.context.get_identified_type(self._mangle(variant_path))
        variant = _AggregateInfo(
            variant_name,
            template.kind,
            definition,
            llvm_type,
            path=variant_path,
            generic_arguments=arguments,
        )
        self._generic_aggregate_variants[key] = variant
        self._complete_aggregate(variant)
        return variant

    def _aggregate_info_for_type(self, value_type: ir.Type) -> _AggregateInfo | None:
        return self._aggregate_infos_by_ir_type.get(id(value_type))

    def _type_key(self, spec: TypeSpec) -> str:
        if spec.is_function:
            parameters = ",".join(
                self._type_key(item) for item in spec.function_parameters
            )
            result = f"func_{self._type_key(spec.function_return)}_{parameters}"
        else:
            result = spec.name
        if spec.generic_arguments:
            result += "_g_" + "_".join(
                f"{len(self._type_key(item))}{self._type_key(item)}"
                for item in spec.generic_arguments
            )
        if spec.pointer_depth:
            result += f"_p{spec.pointer_depth}"
        if spec.is_array:
            result += f"_a{spec.array_size or 0}"
        return result

    def _substitute_generic(self, value, mapping: dict[str, TypeSpec]):
        if isinstance(value, TypeSpec):
            replacement = mapping.get(value.name)
            if replacement is not None and not value.generic_arguments:
                if value.is_array and replacement.is_array:
                    raise CodegenError(
                        "a generic type cannot add an array layer to an array type"
                    )
                return replace(
                    replacement,
                    pointer_depth=replacement.pointer_depth + value.pointer_depth,
                    is_array=value.is_array or replacement.is_array,
                    array_size=(
                        value.array_size if value.is_array else replacement.array_size
                    ),
                    is_const=value.is_const or replacement.is_const,
                    is_volatile=value.is_volatile or replacement.is_volatile,
                    is_once=value.is_once or replacement.is_once,
                    alignment=value.alignment or replacement.alignment,
                )
            changes = {
                item.name: self._substitute_generic(getattr(value, item.name), mapping)
                for item in fields(value)
            }
            return replace(value, **changes)
        if isinstance(value, tuple):
            return tuple(self._substitute_generic(item, mapping) for item in value)
        if isinstance(value, list):
            return [self._substitute_generic(item, mapping) for item in value]
        if is_dataclass(value):
            changes = {
                item.name: self._substitute_generic(getattr(value, item.name), mapping)
                for item in fields(value)
            }
            return replace(value, **changes)
        return value

    def _value_type(self, spec: TypeSpec) -> ir.Type:
        if spec.is_function:
            function_type = self._function_type(
                spec.function_return, spec.function_parameters
            )
            value_type: ir.Type = function_type.as_pointer()
            for _ in range(spec.pointer_depth):
                value_type = value_type.as_pointer()
            return value_type
        aggregate_info = self._aggregate_info_for_spec(spec)
        if aggregate_info is not None:
            if not aggregate_info.building:
                self._complete_aggregate(aggregate_info)
            if aggregate_info.llvm_type is None:
                raise CodegenError(f"type {spec.name!r} has no value representation")
            value_type = aggregate_info.llvm_type
            for _ in range(spec.pointer_depth):
                value_type = value_type.as_pointer()
            if spec.is_array:
                if spec.array_size is None:
                    raise CodegenError("array size could not be inferred")
                value_type = ir.ArrayType(value_type, spec.array_size)
            return value_type
        base_types: dict[str, ir.Type] = {
            "i8": ir.IntType(8),
            "u8": ir.IntType(8),
            "i16": ir.IntType(16),
            "u16": ir.IntType(16),
            "i32": ir.IntType(32),
            "u32": ir.IntType(32),
            "i64": ir.IntType(64),
            "u64": ir.IntType(64),
            "i128": ir.IntType(128),
            "u128": ir.IntType(128),
            "isize": ir.IntType(ctypes.sizeof(ctypes.c_void_p) * 8),
            "usize": ir.IntType(ctypes.sizeof(ctypes.c_void_p) * 8),
            "f32": ir.FloatType(),
            "f64": ir.DoubleType(),
            "bool": ir.IntType(1),
            "void": ir.IntType(8),
        }
        try:
            value_type = base_types[spec.name]
        except KeyError as error:
            raise CodegenError(f"unknown primitive type: {spec.name}") from error
        for _ in range(spec.pointer_depth):
            value_type = value_type.as_pointer()
        if spec.is_array:
            if spec.array_size is None:
                raise CodegenError("array size could not be inferred")
            value_type = ir.ArrayType(value_type, spec.array_size)
        return value_type

    def _type_name(self, spec: TypeSpec) -> str:
        aggregate_info = self._aggregate_info_for_spec(spec)
        if aggregate_info is not None and aggregate_info.kind == "enum":
            underlying_name = self._type_name(aggregate_info.underlying_spec)
            return f"{underlying_name}{'*' * spec.pointer_depth}"
        generic = (
            "<"
            + ", ".join(self._type_name(item) for item in spec.generic_arguments)
            + ">"
            if spec.generic_arguments
            else ""
        )
        array = (
            f"[{spec.array_size if spec.array_size is not None else ''}]"
            if spec.is_array
            else ""
        )
        return f"{spec.name}{generic}{'*' * spec.pointer_depth}{array}"

    @staticmethod
    def _expression_name(expression: Expression) -> str | None:
        if isinstance(expression, Identifier):
            return expression.name
        if isinstance(expression, MemberAccess):
            parent = CodeGenerator._expression_name(expression.value)
            return f"{parent}.{expression.member}" if parent is not None else None
        return None

    @staticmethod
    def _type_size(value_type: ir.Type) -> int:
        if isinstance(value_type, ir.IntType):
            return max(1, (value_type.width + 7) // 8)
        if isinstance(value_type, ir.FloatType):
            return 4
        if isinstance(value_type, ir.DoubleType):
            return 8
        if isinstance(value_type, ir.PointerType):
            return ctypes.sizeof(ctypes.c_void_p)
        if isinstance(value_type, ir.ArrayType):
            return value_type.count * CodeGenerator._type_size(value_type.element)
        raise CodegenError(f"cannot determine the size of cast type {value_type}")

    def _emit_cast(self, cast: Cast) -> tuple[ir.Value, bool]:
        destination_type = self._value_type(cast.target)
        destination_name = self._type_name(cast.target)

        # Integer literals have no fixed source width. Materialize an explicit
        # integer-literal cast at the destination width, with modulo behavior
        # for negative values cast to an unsigned type.
        if isinstance(destination_type, ir.IntType) and destination_type.width > 1:
            integer = self._integer_constant_expression_value(cast.operand)
            if integer is not None:
                return (
                    ir.Constant(
                        destination_type, integer % (1 << destination_type.width)
                    ),
                    False,
                )

        # Arrays are memory objects, so reinterpret their address then load the
        # destination aggregate. LLVM does not permit aggregate-to-aggregate bitcast.
        if isinstance(destination_type, ir.ArrayType):
            if not isinstance(cast.operand, (Identifier, MemberAccess)):
                raise CodegenError("an array cast requires an array variable")
            source_name = self._expression_name(cast.operand)
            try:
                slot, source_type, _, source_spec = self.variables[source_name]
            except KeyError as error:
                raise CodegenError(f"unknown variable: {source_name}") from error
            if not isinstance(source_type, ir.ArrayType):
                raise CodegenError("an array cast requires an array source")
            if self._type_size(source_type) != self._type_size(destination_type):
                raise CodegenError(
                    f"cannot reinterpret array value ({self._type_size(source_type)} bytes) "
                    f"as {destination_name} ({self._type_size(destination_type)} bytes); "
                    "source and destination must have equal byte sizes"
                )
            destination_pointer = self.builder.bitcast(
                slot, destination_type.as_pointer()
            )
            value = self.builder.load(destination_pointer)
            return value, False

        source_value, _ = self._emit_expression(cast.operand)
        source_type = source_value.type
        if isinstance(source_type, ir.ArrayType) or isinstance(
            destination_type, ir.ArrayType
        ):
            raise CodegenError("array casts require array types on both sides")
        if self._type_size(source_type) != self._type_size(destination_type):
            raise CodegenError(
                f"cannot reinterpret {source_type} ({self._type_size(source_type)} bytes) "
                f"as {destination_name} ({self._type_size(destination_type)} bytes); "
                "source and destination must have equal byte sizes"
            )
        if isinstance(source_type, ir.PointerType) != isinstance(
            destination_type, ir.PointerType
        ):
            raise CodegenError(
                "reinterpret casts cannot mix pointer and non-pointer types"
            )
        if isinstance(source_type, ir.IntType) and isinstance(
            destination_type, ir.IntType
        ):
            if source_type.width == 1 and destination_type.width > 1:
                return self.builder.zext(source_value, destination_type), False
            if destination_type.width == 1 and source_type.width > 1:
                return self.builder.trunc(source_value, destination_type), False
        try:
            value = self.builder.bitcast(source_value, destination_type)
        except (TypeError, ValueError) as error:
            raise CodegenError(
                f"cannot reinterpret {source_type} as {destination_type}"
            ) from error
        return value, isinstance(destination_type, (ir.FloatType, ir.DoubleType))

    def _emit_for_type(
        self,
        expression: Expression,
        expected: ir.Type,
        unsigned: bool = False,
        expected_name: str | None = None,
    ) -> ir.Value:
        if isinstance(expected, ir.ArrayType):
            raise CodegenError("array values must be initialized with a string or list")
        aggregate_info = self._aggregate_info_for_type(expected)
        if aggregate_info is not None:
            temporary = self.builder.alloca(expected, name="aggregate.init")
            self._initialize_aggregate(temporary, aggregate_info, expression)
            return self.builder.load(temporary)
        if expected_name == "bool":
            is_bool_expression = isinstance(expression, (BooleanLiteral, Identifier))
            is_bool_expression |= (
                isinstance(expression, Cast) and expression.target.name == "bool"
            )
            is_bool_expression |= (
                isinstance(expression, UnaryOperation)
                and expression.operator == TOKEN_TYPE.LOGICAL_NOT
            )
            is_bool_expression |= isinstance(
                expression, BinaryOperation
            ) and expression.operator in {
                TOKEN_TYPE.IS_EQUAL,
                TOKEN_TYPE.IS_NOT_EQUAL,
                TOKEN_TYPE.LESSER_THAN,
                TOKEN_TYPE.IS_LESSER_EQUAL,
                TOKEN_TYPE.GREATER_THAN,
                TOKEN_TYPE.IS_GREATER_EQUAL,
                TOKEN_TYPE.LOGICAL_AND,
                TOKEN_TYPE.LOGICAL_OR,
                TOKEN_TYPE.LOGICAL_XOR,
            }
            if not is_bool_expression:
                raise CodegenError(
                    "bool variables require a bool value or a bool-producing expression"
                )
        if isinstance(expected, ir.IntType) and isinstance(expression, NumberLiteral):
            integer = self._integer_literal_value(expression)
            if integer is not None:
                if expected_name == "bool":
                    raise CodegenError(
                        "bool variables must be initialized with true or false"
                    )
                return self._integer_constant(
                    integer, expected, unsigned, expression.value
                )
            if expression.token_type == TOKEN_TYPE.FLOAT:
                raise CodegenError(
                    "a floating-point literal cannot initialize an integer type"
                )
        if isinstance(expected, ir.IntType) and isinstance(expression, UnaryOperation):
            if expression.operator in {
                TOKEN_TYPE.PLUS,
                TOKEN_TYPE.MINUS,
            } and isinstance(expression.operand, NumberLiteral):
                integer = self._integer_literal_value(expression.operand)
                if integer is not None:
                    if expression.operator == TOKEN_TYPE.MINUS:
                        integer = -integer
                    return self._integer_constant(
                        integer, expected, unsigned, str(integer)
                    )
        if isinstance(expected, (ir.FloatType, ir.DoubleType)) and isinstance(
            expression, NumberLiteral
        ):
            if expression.token_type == TOKEN_TYPE.FLOAT:
                return ir.Constant(expected, float(expression.value))
            integer = self._integer_literal_value(expression)
            if integer is not None:
                raise CodegenError(
                    "an integer literal cannot initialize a floating-point type"
                )
        if isinstance(expected, (ir.FloatType, ir.DoubleType)) and isinstance(
            expression, TextLiteral
        ):
            raise CodegenError(
                "a character literal cannot initialize a floating-point type"
            )
        if isinstance(expression, NullLiteral):
            if not isinstance(expected, ir.PointerType):
                raise CodegenError("null can only initialize a pointer")
            return ir.Constant(expected, None)
        if (
            isinstance(expression, TextLiteral)
            and expression.token_type == TOKEN_TYPE.STRING
        ):
            value = self._emit_string_pointer(expression)
            return self._coerce(value, expected, expected_name=expected_name)
        value, _ = self._emit_expression(
            expression,
            expected_type=expected,
            expected_name=expected_name,
            expected_unsigned=unsigned,
        )
        return self._coerce(value, expected, expected_name=expected_name)

    @staticmethod
    def _integer_literal_value(expression: NumberLiteral) -> int | None:
        if expression.token_type not in _INTEGER_TOKENS:
            return None
        return int(expression.value, _BASES[expression.token_type])

    @staticmethod
    def _integer_constant_expression_value(expression: Expression) -> int | None:
        if isinstance(expression, NumberLiteral):
            return CodeGenerator._integer_literal_value(expression)
        if isinstance(expression, UnaryOperation) and isinstance(
            expression.operand, NumberLiteral
        ):
            value = CodeGenerator._integer_literal_value(expression.operand)
            if value is None:
                return None
            if expression.operator == TOKEN_TYPE.MINUS:
                return -value
            if expression.operator == TOKEN_TYPE.PLUS:
                return value
        return None

    @staticmethod
    def _integer_constant(
        value: int, expected: ir.IntType, unsigned: bool, spelling: str
    ) -> ir.Constant:
        minimum = 0 if unsigned else -(1 << (expected.width - 1))
        maximum = (
            (1 << expected.width) - 1 if unsigned else (1 << (expected.width - 1)) - 1
        )
        if not minimum <= value <= maximum:
            raise CodegenError(
                f"integer literal {spelling} does not fit in the destination type"
            )
        return ir.Constant(expected, value)

    def _coerce(
        self,
        value: ir.Value,
        expected: ir.Type,
        source_name: str | None = None,
        expected_name: str | None = None,
    ) -> ir.Value:
        if value.type == expected:
            return value
        if isinstance(expected, ir.PointerType):
            if isinstance(value.type, ir.PointerType):
                return self.builder.bitcast(value, expected)
            raise CodegenError(f"cannot convert {value.type} to {expected}")
        if isinstance(value.type, ir.PointerType):
            raise CodegenError(f"cannot convert {value.type} to {expected}")
        if isinstance(expected, ir.IntType) and isinstance(value.type, ir.IntType):
            if value.type.width < expected.width:
                if (
                    source_name
                    and expected_name
                    and not self._integer_names_compatible(source_name, expected_name)
                ):
                    raise CodegenError(
                        f"cannot convert {source_name} to {expected_name}: signedness or width differs"
                    )
                if source_name and source_name.startswith("u"):
                    return self.builder.zext(value, expected)
                return self.builder.sext(value, expected)
            if value.type.width > expected.width:
                if (
                    source_name
                    and expected_name
                    and not self._integer_names_compatible(source_name, expected_name)
                ):
                    raise CodegenError(
                        f"cannot convert {source_name} to {expected_name}: signedness or width differs"
                    )
                return self.builder.trunc(value, expected)
            return value
        if isinstance(expected, (ir.FloatType, ir.DoubleType)):
            if isinstance(value.type, ir.IntType):
                if source_name and (
                    source_name.startswith("u") or source_name == "usize"
                ):
                    return self.builder.uitofp(value, expected)
                return self.builder.sitofp(value, expected)
            if isinstance(value.type, (ir.FloatType, ir.DoubleType)):
                if isinstance(value.type, ir.DoubleType) and isinstance(
                    expected, ir.FloatType
                ):
                    return self.builder.fptrunc(value, expected)
                if isinstance(value.type, ir.FloatType) and isinstance(
                    expected, ir.DoubleType
                ):
                    return self.builder.fpext(value, expected)
                return value
        if isinstance(expected, ir.IntType) and isinstance(
            value.type, (ir.FloatType, ir.DoubleType)
        ):
            if expected_name and (
                expected_name.startswith("u") or expected_name == "usize"
            ):
                return self.builder.fptoui(value, expected)
            return self.builder.fptosi(value, expected)
        raise CodegenError(f"cannot convert {value.type} to {expected}")

    @staticmethod
    def _integer_names_compatible(source: str, destination: str) -> bool:
        def shape(name: str) -> tuple[str, int] | None:
            if name == "bool":
                return ("bool", 1)
            if name in {"isize", "usize"}:
                return (
                    "unsigned" if name == "usize" else "signed",
                    ctypes.sizeof(ctypes.c_void_p) * 8,
                )
            if len(name) >= 2 and name[0] in "iu" and name[1:].isdigit():
                return ("unsigned" if name[0] == "u" else "signed", int(name[1:]))
            return None

        return shape(source) == shape(destination)

    def _validate_value_type(
        self,
        source_name: str,
        source_type: ir.Type,
        destination_name: str | None,
        destination_type: ir.Type,
    ) -> None:
        if destination_name is None:
            return
        source_is_float = isinstance(source_type, (ir.FloatType, ir.DoubleType))
        destination_is_float = isinstance(
            destination_type, (ir.FloatType, ir.DoubleType)
        )
        source_is_integer = isinstance(source_type, ir.IntType)
        destination_is_integer = isinstance(destination_type, ir.IntType)
        if (
            source_is_float != destination_is_float
            or source_is_integer != destination_is_integer
        ):
            raise CodegenError(
                f"cannot use {source_name} value where {destination_name} is required"
            )
        if isinstance(source_type, ir.IntType) and isinstance(
            destination_type, ir.IntType
        ):
            if not self._integer_names_compatible(source_name, destination_name):
                raise CodegenError(
                    f"cannot use {source_name} value where {destination_name} is required; "
                    "integer signedness and bit width must match"
                )
        elif isinstance(source_type, ir.PointerType) and isinstance(
            destination_type, ir.PointerType
        ):
            if source_type != destination_type and "void" not in {
                source_name,
                destination_name,
            }:
                raise CodegenError(
                    f"cannot use {source_name} pointer where {destination_name} is required"
                )

    def _expression_is_float(self, expression: Expression) -> bool:
        if isinstance(expression, NumberLiteral):
            return expression.token_type == TOKEN_TYPE.FLOAT
        if isinstance(expression, UnaryOperation):
            return self._expression_is_float(expression.operand)
        if isinstance(expression, BinaryOperation):
            return self._expression_is_float(
                expression.left
            ) or self._expression_is_float(expression.right)
        return False

    def _expression_spec(self, expression: Expression) -> TypeSpec | None:
        if isinstance(expression, Identifier):
            item = self.variables.get(expression.name)
            return item[3] if item is not None else None
        if isinstance(expression, Call):
            name = self._expression_name(expression.callee)
            if expression.type_arguments:
                generic = self.generic_functions.get(name)
                if generic is None:
                    return None
                path, template = generic
                return self._instantiate_generic_function(
                    path, template, expression.type_arguments
                ).return_type
            symbol = self.functions.get(name)
            if symbol is not None:
                return symbol.return_type
            variable = self.variables.get(name)
            return (
                variable[3].function_return
                if variable and variable[3].is_function
                else None
            )
        if (
            isinstance(expression, UnaryOperation)
            and expression.operator == TOKEN_TYPE.ASTERISK
        ):
            pointer_spec = self._expression_spec(expression.operand)
            if pointer_spec is not None and pointer_spec.pointer_depth > 0:
                return TypeSpec(
                    pointer_spec.name,
                    pointer_spec.pointer_depth - 1,
                    None,
                    False,
                    False,
                    False,
                    None,
                    pointer_spec.function_return,
                    pointer_spec.function_parameters,
                    pointer_spec.aggregate_definition,
                    False,
                    pointer_spec.generic_arguments,
                )
            pointer_info = self._infer_expression_type(expression.operand)
            pointer_name = pointer_info[1] if pointer_info is not None else None
            pointer_depth = (
                len(pointer_name) - len(pointer_name.rstrip("*")) if pointer_name else 0
            )
            if pointer_depth == 0:
                return None
            return TypeSpec(pointer_name[:-pointer_depth], pointer_depth - 1)
        if isinstance(expression, AddressOf):
            value_spec = self._expression_spec(expression.operand)
            if value_spec is None:
                return None
            return TypeSpec(
                value_spec.name,
                value_spec.pointer_depth + 1,
                value_spec.array_size,
                value_spec.is_array,
                False,
                False,
                None,
                value_spec.function_return,
                value_spec.function_parameters,
                value_spec.aggregate_definition,
                False,
                value_spec.generic_arguments,
            )
        if isinstance(expression, MemberAccess):
            parent_spec = self._expression_spec(expression.value)
            if parent_spec is not None:
                info = self._aggregate_info_for_spec(parent_spec)
                if (
                    info is not None
                    and info.kind in {"struct", "union"}
                    and parent_spec.pointer_depth == 0
                ):
                    for field, _ in info.fields:
                        if field.name == expression.member:
                            return field.type_spec
            full_name = self._expression_name(expression)
            item = self.variables.get(full_name) if full_name is not None else None
            return item[3] if item is not None else None
        return None

    def _infer_expression_type(
        self, expression: Expression
    ) -> tuple[ir.Type, str | None] | None:
        if isinstance(expression, Call):
            name = self._expression_name(expression.callee)
            symbol = self.functions.get(name)
            if expression.type_arguments:
                generic = self.generic_functions.get(name)
                if generic is None:
                    raise CodegenError(f"unknown generic function: {name}")
                path, template = generic
                symbol = self._instantiate_generic_function(
                    path, template, expression.type_arguments
                )
            if symbol is not None:
                spec = symbol.return_type
                if spec.name == "void" and not spec.pointer_depth:
                    return None
                return self._value_type(spec), self._type_name(spec)
            variable = self.variables.get(name)
            if variable is not None and variable[3].is_function:
                spec = variable[3].function_return
                if spec.name == "void" and not spec.pointer_depth:
                    return None
                return self._value_type(spec), self._type_name(spec)
            return None
        if isinstance(expression, (NumberLiteral, TextLiteral)):
            if (
                isinstance(expression, TextLiteral)
                and expression.token_type == TOKEN_TYPE.STRING
            ):
                return ir.IntType(8).as_pointer(), None
            return None
        if isinstance(expression, BooleanLiteral):
            return ir.IntType(1), "bool"
        if isinstance(expression, NullLiteral):
            return ir.IntType(8).as_pointer(), None
        if isinstance(expression, MetaValue):
            if expression.name == "size":
                return self._value_type(TypeSpec("usize")), "usize"
            if expression.name == "env":
                if expression.value_argument is None:
                    raise CodegenError("$env requires a string key")
                key = self._decode_text(expression.value_argument).decode("utf-8")
                spec, _ = self._environment_binding(key)
                return self._value_type(spec), self._type_name(spec)
            return ir.IntType(8).as_pointer(), None
        if isinstance(expression, StructLiteral):
            info = self._aggregate_info_for_spec(
                TypeSpec(
                    expression.type_name or "",
                    generic_arguments=expression.type_arguments,
                )
            )
            if info is None:
                raise CodegenError(
                    f"unknown struct type in initializer: {expression.type_name!r}"
                )
            self._complete_aggregate(info)
            return info.llvm_type, self._type_name(
                TypeSpec(
                    expression.type_name or "",
                    generic_arguments=expression.type_arguments,
                )
            )
        if isinstance(expression, (Identifier, MemberAccess)):
            name = self._expression_name(expression)
            enum_value = self._enum_values.get(name)
            if enum_value is not None:
                return enum_value[0].type, enum_value[1]
            function_symbol = self.functions.get(name)
            if function_symbol is not None:
                return function_symbol.function.function_type.as_pointer(), "func"
            if isinstance(expression, MemberAccess):
                member_spec = self._expression_spec(expression)
                if member_spec is not None:
                    return self._value_type(member_spec), self._type_name(member_spec)
            try:
                _, value_type, _, spec = self.variables[name]
            except KeyError as error:
                raise CodegenError(
                    f"unknown variable or module member: {name}"
                ) from error
            return value_type, self._type_name(spec)
        if isinstance(expression, AddressOf) and isinstance(
            expression.operand, (Identifier, MemberAccess)
        ):
            spec = self._expression_spec(expression.operand)
            if spec is None:
                raise CodegenError(
                    f"unknown variable or field: {self._expression_name(expression.operand)}"
                )
            return self._value_type(spec).as_pointer(), f"{self._type_name(spec)}*"
        if (
            isinstance(expression, AddressOf)
            and isinstance(expression.operand, UnaryOperation)
            and expression.operand.operator == TOKEN_TYPE.ASTERISK
        ):
            return self._infer_expression_type(expression.operand.operand)
        if isinstance(expression, Cast):
            return self._value_type(expression.target), self._type_name(
                expression.target
            )
        if isinstance(expression, UnaryOperation):
            if expression.operator == TOKEN_TYPE.ASTERISK:
                pointer_info = self._infer_expression_type(expression.operand)
                if pointer_info is None or not isinstance(
                    pointer_info[0], ir.PointerType
                ):
                    raise CodegenError("cannot dereference a non-pointer value")
                return pointer_info[0].pointee, (pointer_info[1] or "")[:-1]
            if expression.operator == TOKEN_TYPE.LOGICAL_NOT:
                return ir.IntType(1), "bool"
            return self._infer_expression_type(expression.operand)
        if isinstance(expression, BinaryOperation):
            directive = self._operator_directive_for(expression)
            if directive is not None:
                return self._value_type(directive.return_type), self._type_name(
                    directive.return_type
                )
            if expression.operator in {
                TOKEN_TYPE.IS_EQUAL,
                TOKEN_TYPE.IS_NOT_EQUAL,
                TOKEN_TYPE.LESSER_THAN,
                TOKEN_TYPE.IS_LESSER_EQUAL,
                TOKEN_TYPE.GREATER_THAN,
                TOKEN_TYPE.IS_GREATER_EQUAL,
                TOKEN_TYPE.LOGICAL_AND,
                TOKEN_TYPE.LOGICAL_OR,
                TOKEN_TYPE.LOGICAL_XOR,
            }:
                return ir.IntType(1), "bool"
            left = self._infer_expression_type(expression.left)
            right = self._infer_expression_type(expression.right)
            if left is None and right is None:
                return None
            if left is None:
                return right
            if right is None:
                return left
            if isinstance(left[0], (ir.FloatType, ir.DoubleType)) and isinstance(
                right[0], (ir.FloatType, ir.DoubleType)
            ):
                if isinstance(left[0], ir.DoubleType) or isinstance(
                    right[0], ir.DoubleType
                ):
                    return ir.DoubleType(), "f64"
                return ir.FloatType(), "f32"
            if left[0] == right[0] and (
                left[1] == right[1]
                or self._integer_names_compatible(left[1] or "", right[1] or "")
            ):
                return left
            raise CodegenError(
                f"operator operands have incompatible types {left[1]} and {right[1]}"
            )
        return None

    def _common_binary_type(
        self, expression: BinaryOperation
    ) -> tuple[ir.Type, str | None]:
        left_info = self._infer_expression_type(expression.left)
        right_info = self._infer_expression_type(expression.right)
        if (
            isinstance(expression.left, NullLiteral)
            and right_info
            and isinstance(right_info[0], ir.PointerType)
        ):
            return right_info
        if (
            isinstance(expression.right, NullLiteral)
            and left_info
            and isinstance(left_info[0], ir.PointerType)
        ):
            return left_info
        if left_info is None and right_info is None:
            if self._expression_is_float(expression):
                return ir.DoubleType(), "f64"
            return ir.IntType(64), "i64"
        if left_info is None:
            return right_info
        if right_info is None:
            return left_info
        left_type, left_name = left_info
        right_type, right_name = right_info
        if isinstance(left_type, ir.PointerType) and isinstance(
            right_type, ir.PointerType
        ):
            if left_type != right_type:
                raise CodegenError(
                    f"operator operands have incompatible types {left_type} and {right_type}"
                )
            return left_type, left_name
        if isinstance(left_type, (ir.FloatType, ir.DoubleType)) and isinstance(
            right_type, (ir.FloatType, ir.DoubleType)
        ):
            if isinstance(left_type, ir.DoubleType) or isinstance(
                right_type, ir.DoubleType
            ):
                return ir.DoubleType(), "f64"
            return ir.FloatType(), "f32"
        if left_type == right_type and (
            left_name == right_name
            or self._integer_names_compatible(left_name or "", right_name or "")
        ):
            return left_type, left_name
        raise CodegenError(
            f"operator operands have incompatible types {left_name} and {right_name}"
        )

    def _operator_directive_for(
        self, expression: BinaryOperation
    ) -> _FunctionSymbol | None:
        if expression.operator not in {
            TOKEN_TYPE.PLUS,
            TOKEN_TYPE.MINUS,
            TOKEN_TYPE.ASTERISK,
            TOKEN_TYPE.SLASH,
            TOKEN_TYPE.PERCENT,
        }:
            return None
        left_info = self._infer_expression_type(expression.left)
        right_info = self._infer_expression_type(expression.right)
        matches = []
        for (
            operator,
            left_name,
            right_name,
        ), directive in self._operator_directives.items():
            if operator != expression.operator:
                continue
            declaration = directive.declaration
            if not isinstance(declaration, FunctionDeclaration):
                continue
            left_spec = declaration.parameters[0].type_spec
            right_spec = declaration.parameters[1].type_spec
            if not self._directive_operand_matches(
                expression.left, left_info, left_name, left_spec
            ):
                continue
            if not self._directive_operand_matches(
                expression.right, right_info, right_name, right_spec
            ):
                continue
            matches.append(directive)
        if len(matches) > 1:
            raise CodegenError(
                f"ambiguous @{expression.operator.name.lower()} directive for operands"
            )
        return matches[0] if matches else None

    @staticmethod
    def _directive_operand_matches(
        expression: Expression,
        inferred: tuple[ir.Type, str | None] | None,
        declared_name: str,
        declared_spec: TypeSpec,
    ) -> bool:
        if inferred is not None:
            return inferred[1] == declared_name
        if declared_spec.name not in {
            "i8",
            "u8",
            "i16",
            "u16",
            "i32",
            "u32",
            "i64",
            "u64",
            "i128",
            "u128",
            "f32",
            "f64",
            "bool",
            "isize",
            "usize",
        }:
            return False
        if isinstance(expression, BooleanLiteral):
            return declared_spec.name == "bool"
        if isinstance(expression, NumberLiteral):
            if expression.token_type == TOKEN_TYPE.FLOAT:
                return declared_spec.name in {"f32", "f64"}
            return declared_spec.name != "bool"
        if isinstance(expression, TextLiteral):
            return expression.token_type == TOKEN_TYPE.CHARACTER
        return (
            isinstance(expression, UnaryOperation)
            and expression.operator in {TOKEN_TYPE.PLUS, TOKEN_TYPE.MINUS}
            and isinstance(expression.operand, NumberLiteral)
            and (
                declared_spec.name in {"f32", "f64"}
                if expression.operand.token_type == TOKEN_TYPE.FLOAT
                else declared_spec.name != "bool"
            )
        )

    def _emit_operator_directive(
        self,
        expression: BinaryOperation,
        directive: _FunctionSymbol,
        expected_type: ir.Type | None,
        expected_name: str | None,
    ) -> tuple[ir.Value, bool]:
        declaration = directive.declaration
        if not isinstance(declaration, FunctionDeclaration):
            raise CodegenError("invalid internal arithmetic directive")
        left_spec = declaration.parameters[0].type_spec
        right_spec = declaration.parameters[1].type_spec
        left_value = self._emit_for_type(
            expression.left,
            self._value_type(left_spec),
            unsigned=left_spec.name.startswith("u")
            or left_spec.name in {"usize", "bool"},
            expected_name=self._type_name(left_spec),
        )
        right_value = self._emit_for_type(
            expression.right,
            self._value_type(right_spec),
            unsigned=right_spec.name.startswith("u")
            or right_spec.name in {"usize", "bool"},
            expected_name=self._type_name(right_spec),
        )
        result = self.builder.call(directive.function, (left_value, right_value))
        result_name = self._type_name(directive.return_type)
        if expected_type is not None and result.type != expected_type:
            self._validate_value_type(
                result_name, result.type, expected_name, expected_type
            )
            result = self._coerce(result, expected_type, result_name, expected_name)
        return result, isinstance(result.type, (ir.FloatType, ir.DoubleType))

    def _emit_logical_binary(
        self, expression: BinaryOperation
    ) -> tuple[ir.Value, bool]:
        left, _ = self._emit_expression(expression.left, ir.IntType(1), "bool")
        if expression.operator == TOKEN_TYPE.LOGICAL_XOR:
            right, _ = self._emit_expression(expression.right, ir.IntType(1), "bool")
            return self.builder.xor(left, right), False

        function = self.builder.function
        left_block = self.builder.block
        right_block = function.append_basic_block("logic.rhs")
        end_block = function.append_basic_block("logic.end")
        if expression.operator == TOKEN_TYPE.LOGICAL_AND:
            self.builder.cbranch(left, right_block, end_block)
            short_value = ir.Constant(ir.IntType(1), 0)
        else:
            self.builder.cbranch(left, end_block, right_block)
            short_value = ir.Constant(ir.IntType(1), 1)
        self.builder.position_at_end(right_block)
        right, _ = self._emit_expression(expression.right, ir.IntType(1), "bool")
        right_end = self.builder.block
        self.builder.branch(end_block)
        self.builder.position_at_end(end_block)
        result = self.builder.phi(ir.IntType(1), name="logic.result")
        result.add_incoming(short_value, left_block)
        result.add_incoming(right, right_end)
        return result, False

    def _emit_comparison(self, expression: BinaryOperation) -> tuple[ir.Value, bool]:
        left_info = self._infer_expression_type(expression.left)
        right_info = self._infer_expression_type(expression.right)
        if (
            left_info
            and right_info
            and isinstance(left_info[0], ir.PointerType)
            and isinstance(right_info[0], ir.PointerType)
        ):
            if expression.operator not in {
                TOKEN_TYPE.IS_EQUAL,
                TOKEN_TYPE.IS_NOT_EQUAL,
            }:
                raise CodegenError("ordered comparisons are not supported for pointers")
        value_type, value_name = self._common_binary_type(expression)
        unsigned = bool(
            value_name and (value_name.startswith("u") or value_name == "usize")
        )
        left, _ = self._emit_expression(
            expression.left, value_type, value_name, unsigned
        )
        right, _ = self._emit_expression(
            expression.right, value_type, value_name, unsigned
        )
        if left.type != right.type:
            raise CodegenError(
                f"operator operands have different types {left.type} and {right.type}"
            )
        predicates = {
            TOKEN_TYPE.IS_EQUAL: "==",
            TOKEN_TYPE.IS_NOT_EQUAL: "!=",
            TOKEN_TYPE.LESSER_THAN: "<",
            TOKEN_TYPE.IS_LESSER_EQUAL: "<=",
            TOKEN_TYPE.GREATER_THAN: ">",
            TOKEN_TYPE.IS_GREATER_EQUAL: ">=",
        }
        predicate = predicates[expression.operator]
        if isinstance(left.type, (ir.FloatType, ir.DoubleType)):
            float_predicates = {
                "==": "==",
                "!=": "!=",
                "<": "<",
                "<=": "<=",
                ">": ">",
                ">=": ">=",
            }
            if predicate == "!=":
                return (
                    self.builder.fcmp_unordered(
                        float_predicates[predicate], left, right
                    ),
                    False,
                )
            return (
                self.builder.fcmp_ordered(float_predicates[predicate], left, right),
                False,
            )
        if isinstance(left.type, ir.PointerType):
            return self.builder.icmp_unsigned(predicate, left, right), False
        if not isinstance(left.type, ir.IntType):
            raise CodegenError(f"cannot compare values of type {left.type}")
        if unsigned:
            return self.builder.icmp_unsigned(predicate, left, right), False
        return self.builder.icmp_signed(predicate, left, right), False

    def _emit_expression(
        self,
        expression: Expression,
        expected_type: ir.Type | None = None,
        expected_name: str | None = None,
        expected_unsigned: bool = False,
    ) -> tuple[ir.Value, bool]:
        if isinstance(expression, MetaValue):
            if expression.name == "env":
                if expression.value_argument is None:
                    raise CodegenError("$env requires a string key")
                key = self._decode_text(expression.value_argument).decode("utf-8")
                spec, value_expression = self._environment_binding(key)
                value_type = self._value_type(spec)
                value = self._emit_for_type(
                    value_expression,
                    value_type,
                    unsigned=spec.name.startswith("u")
                    or spec.name in {"usize", "bool"},
                    expected_name=self._type_name(spec),
                )
                value_name = self._type_name(spec)
            else:
                compile_time_value = self._meta_value(expression)
                if isinstance(compile_time_value, str):
                    literal = TextLiteral(
                        json.dumps(compile_time_value, ensure_ascii=True),
                        TOKEN_TYPE.STRING,
                    )
                    value, _ = self._emit_expression(literal)
                    value_name = "u8*"
                elif isinstance(compile_time_value, bool):
                    value = ir.Constant(ir.IntType(1), int(compile_time_value))
                    value_name = "bool"
                elif isinstance(compile_time_value, int):
                    value_type = self._value_type(TypeSpec("usize"))
                    value = ir.Constant(value_type, compile_time_value)
                    value_name = "usize"
                else:
                    raise CodegenError("unsupported compile-time meta value")
            if expected_type is not None and value.type != expected_type:
                self._validate_value_type(
                    value_name, value.type, expected_name, expected_type
                )
                value = self._coerce(value, expected_type, value_name, expected_name)
            return value, isinstance(value.type, (ir.FloatType, ir.DoubleType))
        if isinstance(expression, Call):
            value = self._emit_call(expression)
            if value is None:
                raise CodegenError("a void function call cannot be used as a value")
            if expected_type is not None and value.type != expected_type:
                value = self._coerce(value, expected_type, expected_name=expected_name)
            return value, isinstance(value.type, (ir.FloatType, ir.DoubleType))
        if isinstance(expression, NumberLiteral):
            if expected_type is not None:
                return self._emit_for_type(
                    expression, expected_type, expected_unsigned, expected_name
                ), isinstance(expected_type, (ir.FloatType, ir.DoubleType))
            return self._emit_number(expression)
        if isinstance(expression, BooleanLiteral):
            value = ir.Constant(ir.IntType(1), int(expression.value))
            if expected_type is not None and (
                not isinstance(expected_type, ir.IntType) or expected_type.width != 1
            ):
                raise CodegenError("boolean values can only initialize bool values")
            return (
                (self._coerce(value, expected_type, expected_name=expected_name), False)
                if expected_type
                else (value, False)
            )
        if isinstance(expression, TextLiteral):
            if expression.token_type == TOKEN_TYPE.CHARACTER:
                if isinstance(expected_type, (ir.FloatType, ir.DoubleType)):
                    raise CodegenError(
                        "a character literal cannot initialize a floating-point type"
                    )
                raw = self._decode_text(expression)
                if len(raw) != 1:
                    raise CodegenError(
                        "a character literal must encode to exactly one byte"
                    )
                value = ir.Constant(ir.IntType(8), raw[0])
                return (
                    (
                        self._coerce(value, expected_type, expected_name=expected_name),
                        False,
                    )
                    if expected_type
                    else (value, False)
                )
            value = self._emit_string_pointer(expression)
            return (
                (self._coerce(value, expected_type, expected_name=expected_name), False)
                if expected_type
                else (value, False)
            )
        if isinstance(expression, NullLiteral):
            if expected_type is not None and not isinstance(
                expected_type, ir.PointerType
            ):
                raise CodegenError("null can only initialize a pointer")
            value = (
                ir.Constant(expected_type, None)
                if isinstance(expected_type, ir.PointerType)
                else ir.Constant(ir.IntType(8).as_pointer(), None)
            )
            return (value, False)
        if isinstance(expression, StructLiteral):
            info = self._aggregate_info_for_spec(
                TypeSpec(
                    expression.type_name or "",
                    generic_arguments=expression.type_arguments,
                )
            )
            if info is None or info.kind not in {"struct", "union"}:
                raise CodegenError(
                    f"unknown aggregate type in initializer: {expression.type_name!r}"
                )
            self._complete_aggregate(info)
            temporary = self.builder.alloca(info.llvm_type, name="struct.init")
            self._initialize_aggregate(temporary, info, expression)
            return self.builder.load(temporary), False
        if isinstance(expression, Cast):
            value, is_float = self._emit_cast(expression)
            if expected_type is not None and value.type != expected_type:
                raise CodegenError(
                    f"cast type {value.type} does not match expected type {expected_type}"
                )
            return value, is_float
        if isinstance(expression, (Identifier, MemberAccess)):
            name = self._expression_name(expression)
            enum_value = self._enum_values.get(name)
            if enum_value is not None:
                value = enum_value[0]
                if expected_type is not None and value.type != expected_type:
                    value = self._coerce(
                        value, expected_type, enum_value[1], expected_name
                    )
                return value, False
            function_symbol = self.functions.get(name)
            if function_symbol is not None:
                value = function_symbol.function
                if expected_type is not None and value.type != expected_type:
                    value = self._coerce(
                        value, expected_type, expected_name=expected_name
                    )
                return value, False
            lvalue = self._resolve_lvalue(expression)
            if lvalue is None:
                raise CodegenError(f"unknown variable or module member: {name}")
            slot, value_type, is_volatile, spec = lvalue
            if isinstance(value_type, ir.ArrayType):
                raise CodegenError(
                    "array values can only be used in array casts or initializers"
                )
            if expected_type is not None:
                self._validate_value_type(
                    self._type_name(spec), value_type, expected_name, expected_type
                )
            value = self._load_variable(slot, spec)
            if expected_type is not None:
                value = self._coerce(
                    value, expected_type, self._type_name(spec), expected_name
                )
            return value, isinstance(value_type, (ir.FloatType, ir.DoubleType))
        if isinstance(expression, AddressOf):
            if (
                isinstance(expression.operand, UnaryOperation)
                and expression.operand.operator == TOKEN_TYPE.ASTERISK
            ):
                pointer, _ = self._emit_expression(expression.operand.operand)
                return (
                    (
                        self._coerce(
                            pointer, expected_type, expected_name=expected_name
                        ),
                        False,
                    )
                    if expected_type
                    else (pointer, False)
                )
            if not isinstance(expression.operand, (Identifier, MemberAccess)):
                raise CodegenError(
                    "address-of requires a variable or dereferenced pointer"
                )
            lvalue = self._resolve_lvalue(expression.operand)
            if lvalue is None:
                raise CodegenError(
                    f"unknown variable or field: {self._expression_name(expression.operand)}"
                )
            slot, _, _, _ = lvalue
            return (
                (self._coerce(slot, expected_type, expected_name=expected_name), False)
                if expected_type
                else (slot, False)
            )
        if isinstance(expression, UnaryOperation):
            if expression.operator == TOKEN_TYPE.ASTERISK:
                lvalue = self._resolve_lvalue(expression)
                if lvalue is None:
                    raise CodegenError("dereference does not refer to a value")
                slot, value_type, is_volatile, spec = lvalue
                if isinstance(value_type, ir.ArrayType):
                    raise CodegenError(
                        "array values can only be used in array casts or initializers"
                    )
                value = self._load_variable(slot, spec)
                if expected_type is not None:
                    self._validate_value_type(
                        self._type_name(spec), value_type, expected_name, expected_type
                    )
                    value = self._coerce(
                        value, expected_type, self._type_name(spec), expected_name
                    )
                return value, isinstance(value.type, (ir.FloatType, ir.DoubleType))
            if expression.operator == TOKEN_TYPE.LOGICAL_NOT:
                value, _ = self._emit_expression(
                    expression.operand, ir.IntType(1), "bool"
                )
                return self.builder.not_(value), False
            if isinstance(expected_type, ir.IntType) and isinstance(
                expression.operand, NumberLiteral
            ):
                integer = self._integer_literal_value(expression.operand)
                if integer is not None:
                    if expression.operator == TOKEN_TYPE.MINUS:
                        integer = -integer
                    return (
                        self._integer_constant(
                            integer, expected_type, expected_unsigned, str(integer)
                        ),
                        False,
                    )
            value, is_float = self._emit_expression(
                expression.operand, expected_type, expected_name, expected_unsigned
            )
            if expression.operator == TOKEN_TYPE.PLUS:
                return value, is_float
            if expression.operator == TOKEN_TYPE.MINUS:
                if is_float:
                    return self.builder.fsub(ir.Constant(value.type, 0.0), value), True
                return self.builder.sub(ir.Constant(value.type, 0), value), False
            raise CodegenError(f"unsupported unary operator: {expression.operator}")
        if isinstance(expression, BinaryOperation):
            directive = self._operator_directive_for(expression)
            if directive is not None:
                return self._emit_operator_directive(
                    expression, directive, expected_type, expected_name
                )
            if expression.operator in {
                TOKEN_TYPE.LOGICAL_AND,
                TOKEN_TYPE.LOGICAL_OR,
                TOKEN_TYPE.LOGICAL_XOR,
            }:
                return self._emit_logical_binary(expression)
            if expression.operator in {
                TOKEN_TYPE.IS_EQUAL,
                TOKEN_TYPE.IS_NOT_EQUAL,
                TOKEN_TYPE.LESSER_THAN,
                TOKEN_TYPE.IS_LESSER_EQUAL,
                TOKEN_TYPE.GREATER_THAN,
                TOKEN_TYPE.IS_GREATER_EQUAL,
            }:
                return self._emit_comparison(expression)
            if expression.operator in {
                TOKEN_TYPE.LEFT_BITSHIFT,
                TOKEN_TYPE.RIGHT_BITSHIFT,
            }:
                operation_type, operation_name = (
                    (expected_type, expected_name)
                    if isinstance(expected_type, ir.IntType)
                    else self._common_binary_type(expression)
                )
                if not isinstance(operation_type, ir.IntType):
                    raise CodegenError("bit shifts require integer operands")
                unsigned = bool(
                    operation_name
                    and (operation_name.startswith("u") or operation_name == "usize")
                )
                left, _ = self._emit_expression(
                    expression.left, operation_type, operation_name, unsigned
                )
                right, _ = self._emit_expression(
                    expression.right, operation_type, operation_name, unsigned
                )
                operation = (
                    self.builder.shl
                    if expression.operator == TOKEN_TYPE.LEFT_BITSHIFT
                    else (self.builder.lshr if unsigned else self.builder.ashr)
                )
                return operation(left, right), False
            operation_type = expected_type
            operation_name = expected_name
            if operation_type is None:
                left_info = self._infer_expression_type(expression.left)
                right_info = self._infer_expression_type(expression.right)
                if left_info and right_info:
                    if isinstance(
                        left_info[0], (ir.FloatType, ir.DoubleType)
                    ) and isinstance(right_info[0], (ir.FloatType, ir.DoubleType)):
                        operation_type = (
                            ir.DoubleType()
                            if isinstance(left_info[0], ir.DoubleType)
                            or isinstance(right_info[0], ir.DoubleType)
                            else ir.FloatType()
                        )
                        operation_name = (
                            "f64"
                            if isinstance(operation_type, ir.DoubleType)
                            else "f32"
                        )
                    else:
                        operation_type, operation_name = left_info
                elif left_info:
                    operation_type, operation_name = left_info
                elif right_info:
                    operation_type, operation_name = right_info
                else:
                    operation_type = (
                        ir.DoubleType()
                        if self._expression_is_float(expression)
                        else ir.IntType(64)
                    )
                    operation_name = (
                        "f64" if isinstance(operation_type, ir.DoubleType) else "i64"
                    )
            unsigned = bool(
                operation_name
                and (operation_name.startswith("u") or operation_name == "usize")
            )
            left, _ = self._emit_expression(
                expression.left, operation_type, operation_name, unsigned
            )
            right, _ = self._emit_expression(
                expression.right, operation_type, operation_name, unsigned
            )
            if left.type != right.type:
                raise CodegenError(
                    f"operator operands have different types {left.type} and {right.type}"
                )
            is_float = isinstance(left.type, (ir.FloatType, ir.DoubleType))
            if is_float:
                operation = {
                    TOKEN_TYPE.PLUS: self.builder.fadd,
                    TOKEN_TYPE.MINUS: self.builder.fsub,
                    TOKEN_TYPE.ASTERISK: self.builder.fmul,
                    TOKEN_TYPE.SLASH: self.builder.fdiv,
                    TOKEN_TYPE.PERCENT: self.builder.frem,
                }.get(expression.operator)
            else:
                operation = {
                    TOKEN_TYPE.PLUS: self.builder.add,
                    TOKEN_TYPE.MINUS: self.builder.sub,
                    TOKEN_TYPE.ASTERISK: self.builder.mul,
                    TOKEN_TYPE.SLASH: (
                        self.builder.udiv if unsigned else self.builder.sdiv
                    ),
                    TOKEN_TYPE.PERCENT: (
                        self.builder.urem if unsigned else self.builder.srem
                    ),
                }.get(expression.operator)
            if operation is None:
                raise CodegenError(
                    f"unsupported binary operator: {expression.operator}"
                )
            return operation(left, right), is_float
        if isinstance(expression, ArrayLiteral):
            raise CodegenError("array literals are only valid as array initializers")
        raise CodegenError(f"unsupported AST node: {type(expression).__name__}")

    def _emit_call(self, expression: Call, allow_void: bool = False) -> ir.Value | None:
        name = self._expression_name(expression.callee)
        symbol = self.functions.get(name)
        if expression.type_arguments:
            generic = self.generic_functions.get(name)
            if generic is None:
                raise CodegenError(f"unknown generic function: {name}")
            path, template = generic
            symbol = self._instantiate_generic_function(
                path, template, expression.type_arguments
            )
        if symbol is not None:
            function_value = symbol.function
            return_spec = symbol.return_type
            parameter_specs = symbol.parameter_types
        else:
            variable = self.variables.get(name)
            if (
                variable is None
                or not variable[3].is_function
                or variable[3].pointer_depth
            ):
                raise CodegenError(f"unknown function or function pointer: {name}")
            pointer, _, is_volatile, spec = variable
            function_value = self._load_variable(pointer, spec)
            return_spec = spec.function_return
            parameter_specs = spec.function_parameters

        if len(expression.arguments) != len(parameter_specs):
            raise CodegenError(
                f"function {name!r} expects {len(parameter_specs)} argument(s), "
                f"got {len(expression.arguments)}"
            )
        arguments = [
            self._emit_for_type(
                value,
                self._value_type(parameter),
                unsigned=parameter.name.startswith("u")
                or parameter.name in {"usize", "bool"},
                expected_name=self._type_name(parameter),
            )
            for value, parameter in zip(expression.arguments, parameter_specs)
        ]
        result = self.builder.call(function_value, arguments)
        if return_spec.name == "void" and return_spec.pointer_depth == 0:
            if not allow_void:
                raise CodegenError("a void function call cannot be used as a value")
            return None
        return result

    def _emit_number(self, number: NumberLiteral) -> tuple[ir.Value, bool]:
        if number.token_type == TOKEN_TYPE.FLOAT:
            return ir.Constant(ir.DoubleType(), float(number.value)), True
        if number.token_type in _INTEGER_TOKENS:
            value = int(number.value, _BASES[number.token_type])
            return ir.Constant(ir.IntType(64), value), False
        raise CodegenError(f"unsupported numeric token: {number.token_type}")

    def _emit_string_pointer(self, literal: TextLiteral) -> ir.Value:
        raw = self._decode_text(literal)
        global_string = self._add_string_global(raw)
        return self.builder.gep(
            global_string,
            [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), 0)],
            inbounds=True,
        )

    def _add_string_global(self, raw: bytes) -> ir.GlobalVariable:
        array_type = ir.ArrayType(ir.IntType(8), len(raw))
        name = f".nitro.str.{self._string_index}"
        self._string_index += 1
        global_string = ir.GlobalVariable(self.module, array_type, name=name)
        global_string.linkage = "private"
        global_string.global_constant = True
        global_string.unnamed_addr = True
        global_string.initializer = ir.Constant(
            array_type, [ir.Constant(ir.IntType(8), byte) for byte in raw]
        )
        return global_string

    def _constant_string_pointer(self, value: str | bytes) -> ir.Constant:
        raw = value.encode("utf-8") if isinstance(value, str) else value
        global_string = self._add_string_global(raw)
        return global_string.gep(
            [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), 0)],
            inbounds=True,
        )

    @staticmethod
    def _decode_text(literal: TextLiteral) -> bytes:
        quote = "'" if literal.token_type == TOKEN_TYPE.CHARACTER else '"'
        if (
            len(literal.value) < 2
            or literal.value[0] != quote
            or literal.value[-1] != quote
        ):
            raise CodegenError("expected a quoted text literal")
        contents = literal.value[1:-1]
        output = bytearray()
        chunk_start = 0
        index = 0
        while index < len(contents):
            if (
                contents[index] == "\\"
                and index + 2 < len(contents)
                and contents[index + 1] == "0"
                and contents[index + 2] in "xobiu"
            ):
                chunk = contents[chunk_start:index]
                if chunk:
                    try:
                        decoded = python_ast.literal_eval(quote + chunk + quote)
                    except (SyntaxError, ValueError) as error:
                        raise CodegenError(
                            f"invalid string escape in {literal.value}"
                        ) from error
                    output.extend(decoded.encode("utf-8"))

                marker = contents[index + 2]
                base = {"x": 16, "o": 8, "b": 2, "i": 10, "u": 10}[marker]
                digits_start = index + 3
                digits_end = digits_start
                if (
                    marker == "i"
                    and digits_end < len(contents)
                    and contents[digits_end] in "+-"
                ):
                    digits_end += 1
                valid_digits = {
                    2: "01",
                    8: "01234567",
                    10: "0123456789",
                    16: "0123456789abcdefABCDEF",
                }[base]
                digit_count = 0
                while (
                    digits_end < len(contents) and contents[digits_end] in valid_digits
                ):
                    digits_end += 1
                    digit_count += 1
                if digit_count == 0:
                    raise CodegenError(
                        f"numeric string escape {contents[index:digits_end]!r} has no digits"
                    )
                digits = contents[digits_start:digits_end]
                try:
                    value = int(digits, base)
                except ValueError as error:
                    raise CodegenError(
                        f"invalid numeric string escape {contents[index:digits_end]!r}"
                    ) from error
                minimum, maximum = (-128, 127) if marker == "i" else (0, 255)
                if not minimum <= value <= maximum:
                    kind = "signed byte" if marker == "i" else "byte"
                    raise CodegenError(
                        f"numeric string escape {contents[index:digits_end]!r} "
                        f"does not fit in a {kind} ({minimum} through {maximum})"
                    )
                output.append(value & 0xFF)
                index = digits_end
                chunk_start = index
                continue
            if contents[index] == "\\" and index + 1 < len(contents):
                index += 2
            else:
                index += 1

        chunk = contents[chunk_start:]
        if chunk:
            try:
                decoded = python_ast.literal_eval(quote + chunk + quote)
            except (SyntaxError, ValueError) as error:
                raise CodegenError(
                    f"invalid string escape in {literal.value}"
                ) from error
            output.extend(decoded.encode("utf-8"))
        return bytes(output)


def generate_module(
    node: Expression | Program,
    module_name: str = "nitro",
    entry_name: str | None = None,
    target_triple: str | None = None,
    env: Mapping[str, tuple[str, str] | str] | None = None,
) -> ir.Module:
    return CodeGenerator(module_name, target_triple, env).generate(node, entry_name)


def compile_source(
    source: str,
    module_name: str = "nitro",
    entry_name: str | None = None,
    target_triple: str | None = None,
    env: Mapping[str, tuple[str, str] | str] | None = None,
) -> ir.Module:
    tokens = Lexer(source).tokenize()
    node = Parser(tokens).parse()
    if isinstance(node, Program):
        source_module_name = Path(module_name).stem
        return CodeGenerator(module_name, target_triple, env).generate_sources(
            {source_module_name: node}, entry_name
        )
    return generate_module(node, module_name, entry_name, target_triple, env)


def compile_sources(
    sources: dict[str, str],
    module_name: str = "nitro_program",
    entry_name: str | None = None,
    library_mode: bool = False,
    target_triple: str | None = None,
    env: Mapping[str, tuple[str, str] | str] | None = None,
) -> ir.Module:
    programs = {
        name: Parser(Lexer(source).tokenize()).parse()
        for name, source in sources.items()
    }
    return compile_programs(
        programs,
        module_name=module_name,
        entry_name=entry_name,
        library_mode=library_mode,
        target_triple=target_triple,
        env=env,
    )


def compile_programs(
    programs: dict[str, Program],
    module_name: str = "nitro_program",
    entry_name: str | None = None,
    library_mode: bool = False,
    target_triple: str | None = None,
    env: Mapping[str, tuple[str, str] | str] | None = None,
    warning_handler: Callable[[str], None] | None = None,
) -> ir.Module:
    """Generate IR from already-parsed source modules without parsing again."""
    if any(not isinstance(program, Program) for program in programs.values()):
        raise CodegenError("each source file must contain a Nitro module program")
    return CodeGenerator(
        module_name,
        target_triple=target_triple,
        env=env,
        warning_handler=warning_handler,
    ).generate_sources(programs, entry_name, library_mode)


def verify_module(module: ir.Module):
    try:
        return Backend.verify_module(module)
    except Backend.BackendError as error:
        raise CodegenError(str(error)) from error


def compile_module(
    module: ir.Module, target_triple: str | None = None, optimization: int = 0
) -> bytes:
    try:
        return Backend.compile_module(module, target_triple, optimization)
    except Backend.BackendError as error:
        raise CodegenError(str(error)) from error
