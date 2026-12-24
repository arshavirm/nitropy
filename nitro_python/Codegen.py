import ast as python_ast
import ctypes
import re
from dataclasses import dataclass
from pathlib import Path

import llvmlite.binding as llvm
from llvmlite import ir
from llvmlite.ir import instructions

from .AST import (
    AddressOf, ArrayLiteral, BinaryOperation, Block, BooleanLiteral, Cast, EntryPoint,
    Expression, Identifier, IfStatement, ImportDeclaration, MemberAccess,
    ModuleDeclaration, NullLiteral, NumberLiteral, Program, Statement, TextLiteral,
    TypeSpec, UnaryOperation, VariableDeclaration,
)
from .Lexer import Lexer
from .Parser import Parser
from .Token import TOKEN_TYPE


_INTEGER_TOKENS = {
    TOKEN_TYPE.INTEGER, TOKEN_TYPE.BINARY, TOKEN_TYPE.OCTAL,
    TOKEN_TYPE.HEXADECIMAL,
}
_BASES = {
    TOKEN_TYPE.INTEGER: 10,
    TOKEN_TYPE.BINARY: 2,
    TOKEN_TYPE.OCTAL: 8,
    TOKEN_TYPE.HEXADECIMAL: 16,
}
_MODULE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class CodegenError(Exception):
    """Raised when an AST node cannot be lowered to LLVM IR."""


@dataclass(frozen=True)
class _GlobalSymbol:
    path: tuple[str, ...]
    declaration: VariableDeclaration
    spec: TypeSpec
    pointer: ir.GlobalVariable
    value_type: ir.Type


@dataclass(frozen=True)
class _ModuleInfo:
    path: tuple[str, ...]
    exported: bool


class _VolatileLoad(instructions.LoadInstr):
    def descr(self, buf):
        (ptr,) = self.operands
        align = f", align {self.align}" if self.align is not None else ""
        buf.append(f"load volatile {self.type}, {ptr.type} {ptr.get_reference()}{align}"
                   f"{self._stringify_metadata(leading_comma=True)}\n")


class _VolatileStore(instructions.StoreInstr):
    def __init__(self, parent, value, ptr, align=None):
        super().__init__(parent, value, ptr)
        self.align = align

    def descr(self, buf):
        value, ptr = self.operands
        align = f", align {self.align}" if self.align is not None else ""
        buf.append(f"store volatile {value.type} {value.get_reference()}, "
                   f"{ptr.type} {ptr.get_reference()}{align}"
                   f"{self._stringify_metadata(leading_comma=True)}\n")


class CodeGenerator:
    def __init__(self, module_name: str = "nitro") -> None:
        self.module = ir.Module(name=module_name)
        self.builder: ir.IRBuilder | None = None
        self.variables: dict[str, tuple[ir.Value, ir.Type, bool, TypeSpec]] = {}
        self._scopes: list[set[str]] = []
        self._string_index = 0

    def generate(self, node: Expression | Program, entry_name: str | None = None) -> ir.Module:
        if isinstance(node, Program):
            source_module_name = Path(self.module.name).stem
            return self.generate_sources({source_module_name: node}, entry_name)

        result_info = self._infer_expression_type(node)
        if result_info is not None:
            result_type = result_info[0]
        else:
            result_type = ir.DoubleType() if self._expression_is_float(node) else ir.IntType(64)
        function = ir.Function(self.module, ir.FunctionType(result_type, ()), name="nitro_expr")
        self.builder = ir.IRBuilder(function.append_basic_block(name="entry"))
        value, is_float = self._emit_expression(node)
        if isinstance(result_type, ir.DoubleType) and not is_float:
            value = self.builder.sitofp(value, ir.DoubleType())
        self.builder.ret(value)
        return self.module

    def _generate_program(self, program: Program, entry_name: str | None) -> ir.Module:
        if program.entries:
            if entry_name is None:
                raise CodegenError("an entry name is required when compiling a program with entries")
            matches = [entry for entry in program.entries if entry.name == entry_name]
            if not matches:
                available = ", ".join(entry.name for entry in program.entries)
                raise CodegenError(f"entry {entry_name!r} does not exist; available entries: {available}")
            if len(matches) != 1:
                raise CodegenError(f"entry {entry_name!r} is declared more than once")
            statements = matches[0].statements
            function_name = entry_name
        else:
            statements = program.statements if program.statements is not None else program.declarations
            function_name = "nitro_main"

        function = ir.Function(self.module, ir.FunctionType(ir.VoidType(), ()), name=function_name)
        self.builder = ir.IRBuilder(function.append_basic_block(name="entry"))
        self._emit_statements(statements)
        self.builder.ret_void()
        return self.module

    def generate_sources(self, programs: dict[str, Program],
                         entry_name: str | None = None,
                         library_mode: bool = False) -> ir.Module:
        """Compile a dependency set of file modules into one LLVM module."""
        self._source_programs = programs
        self._global_symbols: dict[tuple[str, ...], _GlobalSymbol] = {}
        self._module_infos: dict[tuple[str, ...], _ModuleInfo] = {}
        self._module_imports: dict[tuple[str, ...], list[ImportDeclaration]] = {}
        self._static_globals: set[tuple[str, ...]] = set()

        for name, program in programs.items():
            if _MODULE_NAME.fullmatch(name) is None:
                raise CodegenError(f"invalid module name: {name!r}")
            root = (name,)
            self._module_infos[root] = _ModuleInfo(root, True)
            self._register_module_contents(root, program.statements or program.declarations)

        for path, symbol in self._global_symbols.items():
            spec = symbol.spec
            value = self._constant_initializer(symbol.declaration.initializer,
                                               symbol.value_type, spec)
            if value is not None:
                symbol.pointer.initializer = value
                self._static_globals.add(path)
            elif spec.is_const:
                raise CodegenError(
                    f"const module variable {'.'.join(path)!r} needs a constant initializer"
                )

        entries = [(module_name, entry)
                   for module_name, program in programs.items()
                   for entry in program.entries]
        selected: tuple[str, EntryPoint] | None = None
        if library_mode:
            selected = None
        elif entry_name is not None:
            matches = [(module_name, entry) for module_name, entry in entries
                       if entry.name == entry_name]
            if not matches:
                available = ", ".join(entry.name for _, entry in entries) or "none"
                raise CodegenError(f"entry {entry_name!r} does not exist; available entries: {available}")
            if len(matches) != 1:
                raise CodegenError(f"entry {entry_name!r} is declared more than once")
            selected = matches[0]
        elif entries:
            if len(entries) > 1:
                available = ", ".join(entry.name for _, entry in entries)
                raise CodegenError(f"an entry name is required; available entries: {available}")
            raise CodegenError("an entry name is required when compiling a program with entries")

        function_name = (selected[1].name if selected else
                         "__nitro_init" if library_mode else "nitro_main")
        function = ir.Function(self.module, ir.FunctionType(ir.VoidType(), ()), name=function_name)
        if library_mode:
            function.linkage = "internal"
        self.builder = ir.IRBuilder(function.append_basic_block(name="entry"))

        for module_name, program in programs.items():
            root = (module_name,)
            self.variables = self._visible_variables(root)
            self._emit_module_initializers(root, program.statements or program.declarations)

        for module_name, program in programs.items():
            root = (module_name,)
            self.variables = self._visible_variables(root)
            self._emit_runtime_statements(root, program.statements or program.declarations)

        if selected is not None:
            module_name, entry = selected
            self.variables = self._visible_variables((module_name,))
            self._emit_statements(entry.statements)

        self.builder.ret_void()
        return self.module

    def _register_module_contents(self, module_path: tuple[str, ...],
                                  statements: tuple[Statement, ...]) -> None:
        self._module_imports.setdefault(module_path, [])
        for statement in statements:
            if isinstance(statement, ImportDeclaration):
                self._module_imports[module_path].append(statement)
            elif isinstance(statement, VariableDeclaration):
                symbol_path = (*module_path, statement.name)
                if symbol_path in self._global_symbols:
                    raise CodegenError(f"duplicate module symbol: {'.'.join(symbol_path)}")
                spec = self._effective_global_spec(statement)
                if spec.is_const and statement.initializer is None:
                    raise CodegenError(f"const variable {statement.name!r} needs an initializer")
                value_type = self._value_type(spec)
                mangled_name = "__nitro_" + "_".join(
                    f"{len(part)}{part}" for part in symbol_path
                )
                pointer = ir.GlobalVariable(self.module, value_type, name=mangled_name)
                pointer.linkage = "linkonce_odr" if statement.exported else "internal"
                pointer.global_constant = spec.is_const
                if spec.alignment is not None:
                    pointer.align = spec.alignment
                pointer.initializer = ir.Constant(value_type, None)
                self._global_symbols[symbol_path] = _GlobalSymbol(
                    symbol_path, statement, spec, pointer, value_type
                )
            elif isinstance(statement, ModuleDeclaration):
                child_path = (*module_path, statement.name)
                if child_path in self._module_infos:
                    raise CodegenError(f"duplicate module: {'.'.join(child_path)}")
                self._module_infos[child_path] = _ModuleInfo(child_path, statement.exported)
                self._register_module_contents(child_path, statement.statements)

    def _effective_global_spec(self, declaration: VariableDeclaration) -> TypeSpec:
        spec = declaration.type_spec
        if not spec.is_array or spec.array_size is not None:
            return spec
        initializer = declaration.initializer
        if isinstance(initializer, ArrayLiteral):
            size = len(initializer.elements)
        elif isinstance(initializer, TextLiteral) and initializer.token_type == TOKEN_TYPE.STRING:
            size = len(self._decode_text(initializer).encode("utf-8"))
        else:
            raise CodegenError("an unsized array needs a string or array initializer")
        if size <= 0:
            raise CodegenError("an array length must be positive")
        return TypeSpec(spec.name, spec.pointer_depth, size, spec.is_array,
                        spec.is_const, spec.is_volatile, spec.alignment)

    def _is_exported_to_other_file(self, path: tuple[str, ...]) -> bool:
        if len(path) < 2 or not self._global_symbols[path].declaration.exported:
            return False
        for length in range(2, len(path)):
            module = self._module_infos.get(path[:length])
            if module is None or not module.exported:
                return False
        return True

    def _visible_variables(self, context: tuple[str, ...]) -> dict[str, tuple[ir.Value, ir.Type, bool, TypeSpec]]:
        visible: dict[str, tuple[ir.Value, ir.Type, bool, TypeSpec]] = {}
        root = context[0]

        def bind(name: str, symbol: _GlobalSymbol) -> None:
            value = (symbol.pointer, symbol.value_type,
                     symbol.spec.is_volatile, symbol.spec)
            existing = visible.get(name)
            if existing is not None and existing[0] is not symbol.pointer:
                raise CodegenError(f"ambiguous imported or module member: {name}")
            visible[name] = value

        for path, symbol in self._global_symbols.items():
            if path[0] != root:
                continue
            owner = path[:-1]
            if owner == context or (len(owner) < len(context) and context[:len(owner)] == owner):
                bind(path[-1], symbol)
            elif owner[:len(context)] == context:
                bind(".".join(path[len(context):]), symbol)

        ancestors = [context[:depth] for depth in range(1, len(context) + 1)]
        for scope in ancestors:
            for import_declaration in self._module_imports.get(scope, ()):
                imported_root = import_declaration.path[0]
                target_prefix = (imported_root,)
                if imported_root not in self._source_programs:
                    raise CodegenError(f"imported module {imported_root!r} was not loaded")
                if len(import_declaration.path) == 1:
                    for path, symbol in self._global_symbols.items():
                        if path[0] == imported_root and self._is_exported_to_other_file(path):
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
                    self._module_infos.get(target_prefix[:depth], _ModuleInfo((), False)).exported
                    for depth in range(2, len(target_prefix) + 1)
                ):
                    raise CodegenError(f"imported member {'.'.join(target_prefix)!r} does not exist or is private")
                for path, symbol in self._global_symbols.items():
                    if path[:len(target_prefix)] == target_prefix and self._is_exported_to_other_file(path):
                        alias = target_prefix[-1] + "." + ".".join(path[len(target_prefix):])
                        bind(alias, symbol)

        return visible

    def _emit_module_initializers(self, module_path: tuple[str, ...],
                                  statements: tuple[Statement, ...]) -> None:
        self.variables = self._visible_variables(module_path)
        for statement in statements:
            if isinstance(statement, VariableDeclaration):
                symbol_path = (*module_path, statement.name)
                symbol = self._global_symbols[symbol_path]
                if statement.initializer is None or symbol_path in self._static_globals:
                    continue
                spec = symbol.spec
                if spec.is_array:
                    self._initialize_array(symbol.pointer, symbol.value_type, spec,
                                           statement.initializer)
                    continue
                value = self._emit_for_type(
                    statement.initializer, symbol.value_type,
                    unsigned=spec.name.startswith("u") or spec.name in {"usize", "bool"},
                    expected_name=spec.name,
                )
                if spec.is_volatile:
                    self.builder._insert(_VolatileStore(
                        self.builder.block, value, symbol.pointer, spec.alignment
                    ))
                else:
                    self.builder.store(value, symbol.pointer, align=spec.alignment)
            elif isinstance(statement, ModuleDeclaration):
                self._emit_module_initializers((*module_path, statement.name), statement.statements)
                self.variables = self._visible_variables(module_path)

    def _emit_runtime_statements(self, module_path: tuple[str, ...],
                                 statements: tuple[Statement, ...]) -> None:
        self.variables = self._visible_variables(module_path)
        for statement in statements:
            if isinstance(statement, IfStatement):
                self._emit_if(statement)
            elif isinstance(statement, ModuleDeclaration):
                self._emit_runtime_statements((*module_path, statement.name), statement.statements)
                self.variables = self._visible_variables(module_path)
            elif isinstance(statement, (ImportDeclaration, VariableDeclaration)):
                continue

    def _constant_initializer(self, expression: Expression | None, value_type: ir.Type,
                              spec: TypeSpec) -> ir.Constant | None:
        if expression is None:
            return ir.Constant(value_type, None)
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
                    integer, value_type,
                    spec.name.startswith("u") or spec.name == "usize", expression.value
                )
        if isinstance(expression, UnaryOperation) and isinstance(expression.operand, NumberLiteral):
            integer = self._integer_literal_value(expression.operand)
            if integer is not None and isinstance(value_type, ir.IntType):
                if expression.operator == TOKEN_TYPE.MINUS:
                    integer = -integer
                elif expression.operator != TOKEN_TYPE.PLUS:
                    return None
                return self._integer_constant(
                    integer, value_type,
                    spec.name.startswith("u") or spec.name == "usize", str(integer)
                )
            if (expression.operator in {TOKEN_TYPE.PLUS, TOKEN_TYPE.MINUS}
                    and expression.operand.token_type == TOKEN_TYPE.FLOAT):
                if isinstance(value_type, (ir.FloatType, ir.DoubleType)):
                    value = float(expression.operand.value)
                    return ir.Constant(value_type, -value if expression.operator == TOKEN_TYPE.MINUS else value)
        if isinstance(expression, BooleanLiteral) and spec.name == "bool":
            return ir.Constant(value_type, int(expression.value))
        if isinstance(expression, NullLiteral) and isinstance(value_type, ir.PointerType):
            return ir.Constant(value_type, None)
        if isinstance(expression, TextLiteral) and expression.token_type == TOKEN_TYPE.CHARACTER:
            raw = self._decode_text(expression).encode("utf-8")
            if len(raw) == 1 and isinstance(value_type, ir.IntType):
                return ir.Constant(value_type, raw[0])
        if isinstance(expression, TextLiteral) and expression.token_type == TOKEN_TYPE.STRING:
            if isinstance(value_type, ir.ArrayType) and isinstance(value_type.element, ir.IntType):
                raw = self._decode_text(expression).encode("utf-8")
                if len(raw) != value_type.count:
                    raise CodegenError("string length does not match the array length")
                return ir.Constant(value_type, [ir.Constant(value_type.element, byte)
                                                for byte in raw])
        if isinstance(expression, ArrayLiteral) and isinstance(value_type, ir.ArrayType):
            if len(expression.elements) != value_type.count:
                raise CodegenError("array initializer has the wrong number of elements")
            values = [self._constant_initializer(item, value_type.element, spec)
                      for item in expression.elements]
            if all(value is not None for value in values):
                return ir.Constant(value_type, values)
        return None

    def _emit_statements(self, statements: tuple[Statement, ...]) -> None:
        self._scopes.append(set())
        try:
            for statement in statements:
                if isinstance(statement, VariableDeclaration):
                    if statement.exported:
                        raise CodegenError("export is only valid for module-level declarations")
                    self._emit_declaration(statement)
                elif isinstance(statement, IfStatement):
                    self._emit_if(statement)
                else:
                    raise CodegenError(f"unsupported statement: {type(statement).__name__}")
        finally:
            self._scopes.pop()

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

        for index, (condition, body) in enumerate(statement.branches):
            self.builder.position_at_end(condition_block)
            info = self._infer_expression_type(condition)
            if info is None or info[0] != ir.IntType(1) or info[1] != "bool":
                raise CodegenError("if conditions must evaluate to bool")
            condition_value, _ = self._emit_expression(condition)
            body_block = function.append_basic_block("if.then")
            has_following = index + 1 < len(statement.branches) or statement.else_block is not None
            next_block = function.append_basic_block("if.next") if has_following else merge_block
            self.builder.cbranch(condition_value, body_block, next_block)

            self.builder.position_at_end(body_block)
            self._emit_block(body)
            self.builder.branch(merge_block)
            condition_block = next_block

        if statement.else_block is not None:
            self.builder.position_at_end(condition_block)
            self._emit_block(statement.else_block)
            self.builder.branch(merge_block)

        self.builder.position_at_end(merge_block)

    def _emit_declaration(self, declaration: VariableDeclaration) -> None:
        spec = declaration.type_spec
        if not self._scopes:
            self._scopes.append(set())
        if declaration.name in self._scopes[-1]:
            raise CodegenError(f"duplicate variable: {declaration.name}")
        if spec.name == "void" and spec.pointer_depth == 0:
            raise CodegenError("a variable cannot have type void")
        if spec.is_const and declaration.initializer is None:
            raise CodegenError(f"const variable {declaration.name!r} needs an initializer")

        if spec.is_array and spec.array_size is None:
            if isinstance(declaration.initializer, ArrayLiteral):
                spec = TypeSpec(spec.name, spec.pointer_depth,
                                len(declaration.initializer.elements), True,
                                spec.is_const, spec.is_volatile, spec.alignment)
            elif isinstance(declaration.initializer, TextLiteral) and declaration.initializer.token_type == TOKEN_TYPE.STRING:
                spec = TypeSpec(spec.name, spec.pointer_depth,
                                len(self._decode_text(declaration.initializer).encode("utf-8")), True,
                                spec.is_const, spec.is_volatile, spec.alignment)
            else:
                raise CodegenError("an unsized array needs a string or array initializer")

        value_type = self._value_type(spec)
        slot = self.builder.alloca(value_type, name=declaration.name)
        if spec.alignment is not None:
            slot.align = spec.alignment
        self.variables[declaration.name] = (slot, value_type, spec.is_volatile, spec)
        self._scopes[-1].add(declaration.name)

        initializer = declaration.initializer
        if initializer is None:
            return
        if spec.is_array:
            if isinstance(initializer, Cast):
                value, _ = self._emit_expression(initializer)
                if value.type != value_type:
                    raise CodegenError(f"cast produced {value.type}; expected {value_type}")
                self.builder.store(value, slot, align=spec.alignment)
            else:
                self._initialize_array(slot, value_type, spec, initializer)
            return
        value = self._emit_for_type(
            initializer, value_type,
            unsigned=spec.name.startswith("u") or spec.name in {"usize", "bool"},
            expected_name=spec.name,
        )
        if spec.is_volatile:
            self.builder._insert(_VolatileStore(self.builder.block, value, slot, spec.alignment))
        else:
            self.builder.store(value, slot, align=spec.alignment)

    def _initialize_array(self, slot: ir.Value, array_type: ir.ArrayType,
                          spec: TypeSpec, initializer: Expression) -> None:
        if isinstance(initializer, TextLiteral) and initializer.token_type == TOKEN_TYPE.STRING:
            raw = self._decode_text(initializer).encode("utf-8")
            values: tuple[Expression, ...] = tuple(
                NumberLiteral(str(byte), TOKEN_TYPE.INTEGER) for byte in raw
            )
        elif isinstance(initializer, ArrayLiteral):
            values = initializer.elements
        else:
            raise CodegenError("array initializer must be a string or brace-enclosed list")
        if len(values) != array_type.count:
            raise CodegenError(
                f"array {array_type.count} elements long cannot be initialized with {len(values)} elements"
            )
        element_type = array_type.element
        for index, expression in enumerate(values):
            address = self.builder.gep(
                slot, [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), index)],
                inbounds=True,
            )
            value = self._emit_for_type(
                expression, element_type,
                unsigned=spec.name.startswith("u") or spec.name in {"usize", "bool"},
                expected_name=spec.name,
            )
            if spec.is_volatile:
                self.builder._insert(_VolatileStore(self.builder.block, value, address))
            else:
                self.builder.store(value, address)

    def _value_type(self, spec: TypeSpec) -> ir.Type:
        base_types: dict[str, ir.Type] = {
            "i8": ir.IntType(8), "u8": ir.IntType(8),
            "i16": ir.IntType(16), "u16": ir.IntType(16),
            "i32": ir.IntType(32), "u32": ir.IntType(32),
            "i64": ir.IntType(64), "u64": ir.IntType(64),
            "i128": ir.IntType(128), "u128": ir.IntType(128),
            "isize": ir.IntType(ctypes.sizeof(ctypes.c_void_p) * 8),
            "usize": ir.IntType(ctypes.sizeof(ctypes.c_void_p) * 8),
            "f32": ir.FloatType(), "f64": ir.DoubleType(),
            "bool": ir.IntType(1), "void": ir.IntType(8),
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

    @staticmethod
    def _type_name(spec: TypeSpec) -> str:
        return f"{spec.name}{'*' * spec.pointer_depth}"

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
                raise CodegenError("reinterpret casts require source and destination to have equal byte sizes")
            destination_pointer = self.builder.bitcast(slot, destination_type.as_pointer())
            value = self.builder.load(destination_pointer)
            return value, False

        source_value, _ = self._emit_expression(cast.operand)
        source_type = source_value.type
        if isinstance(source_type, ir.ArrayType) or isinstance(destination_type, ir.ArrayType):
            raise CodegenError("array casts require array types on both sides")
        if self._type_size(source_type) != self._type_size(destination_type):
            raise CodegenError("reinterpret casts require source and destination to have equal byte sizes")
        if isinstance(source_type, ir.PointerType) != isinstance(destination_type, ir.PointerType):
            raise CodegenError("reinterpret casts cannot mix pointer and non-pointer types")
        if isinstance(source_type, ir.IntType) and isinstance(destination_type, ir.IntType):
            if source_type.width == 1 and destination_type.width > 1:
                return self.builder.zext(source_value, destination_type), False
            if destination_type.width == 1 and source_type.width > 1:
                return self.builder.trunc(source_value, destination_type), False
        try:
            value = self.builder.bitcast(source_value, destination_type)
        except (TypeError, ValueError) as error:
            raise CodegenError(f"cannot reinterpret {source_type} as {destination_type}") from error
        return value, isinstance(destination_type, (ir.FloatType, ir.DoubleType))

    def _emit_for_type(self, expression: Expression, expected: ir.Type,
                       unsigned: bool = False, expected_name: str | None = None) -> ir.Value:
        if isinstance(expected, ir.ArrayType):
            raise CodegenError("array values must be initialized with a string or list")
        if expected_name == "bool":
            is_bool_expression = isinstance(expression, (BooleanLiteral, Identifier))
            is_bool_expression |= isinstance(expression, Cast) and expression.target.name == "bool"
            is_bool_expression |= (
                isinstance(expression, UnaryOperation)
                and expression.operator == TOKEN_TYPE.LOGICAL_NOT
            )
            is_bool_expression |= (
                isinstance(expression, BinaryOperation)
                and expression.operator in {
                    TOKEN_TYPE.IS_EQUAL, TOKEN_TYPE.IS_NOT_EQUAL,
                    TOKEN_TYPE.LESSER_THAN, TOKEN_TYPE.IS_LESSER_EQUAL,
                    TOKEN_TYPE.GREATER_THAN, TOKEN_TYPE.IS_GREATER_EQUAL,
                    TOKEN_TYPE.LOGICAL_AND, TOKEN_TYPE.LOGICAL_OR,
                    TOKEN_TYPE.LOGICAL_XOR,
                }
            )
            if not is_bool_expression:
                raise CodegenError("bool variables require a bool value or a bool-producing expression")
        if isinstance(expected, ir.IntType) and isinstance(expression, NumberLiteral):
            integer = self._integer_literal_value(expression)
            if integer is not None:
                if expected_name == "bool":
                    raise CodegenError("bool variables must be initialized with true or false")
                return self._integer_constant(integer, expected, unsigned, expression.value)
            if expression.token_type == TOKEN_TYPE.FLOAT:
                raise CodegenError("a floating-point literal cannot initialize an integer type")
        if isinstance(expected, ir.IntType) and isinstance(expression, UnaryOperation):
            if expression.operator in {TOKEN_TYPE.PLUS, TOKEN_TYPE.MINUS} and isinstance(expression.operand, NumberLiteral):
                integer = self._integer_literal_value(expression.operand)
                if integer is not None:
                    if expression.operator == TOKEN_TYPE.MINUS:
                        integer = -integer
                    return self._integer_constant(integer, expected, unsigned, str(integer))
        if isinstance(expected, (ir.FloatType, ir.DoubleType)) and isinstance(expression, NumberLiteral):
            if expression.token_type == TOKEN_TYPE.FLOAT:
                return ir.Constant(expected, float(expression.value))
            integer = self._integer_literal_value(expression)
            if integer is not None:
                raise CodegenError("an integer literal cannot initialize a floating-point type")
        if isinstance(expected, (ir.FloatType, ir.DoubleType)) and isinstance(expression, TextLiteral):
            raise CodegenError("a character literal cannot initialize a floating-point type")
        if isinstance(expression, NullLiteral):
            if not isinstance(expected, ir.PointerType):
                raise CodegenError("null can only initialize a pointer")
            return ir.Constant(expected, None)
        if isinstance(expression, TextLiteral) and expression.token_type == TOKEN_TYPE.STRING:
            value = self._emit_string_pointer(expression)
            return self._coerce(value, expected, expected_name=expected_name)
        value, _ = self._emit_expression(
            expression, expected_type=expected, expected_name=expected_name,
            expected_unsigned=unsigned,
        )
        return self._coerce(value, expected, expected_name=expected_name)

    @staticmethod
    def _integer_literal_value(expression: NumberLiteral) -> int | None:
        if expression.token_type not in _INTEGER_TOKENS:
            return None
        return int(expression.value, _BASES[expression.token_type])

    @staticmethod
    def _integer_constant(value: int, expected: ir.IntType, unsigned: bool,
                          spelling: str) -> ir.Constant:
        minimum = 0 if unsigned else -(1 << (expected.width - 1))
        maximum = ((1 << expected.width) - 1 if unsigned
                   else (1 << (expected.width - 1)) - 1)
        if not minimum <= value <= maximum:
            raise CodegenError(f"integer literal {spelling} does not fit in the destination type")
        return ir.Constant(expected, value)

    def _coerce(self, value: ir.Value, expected: ir.Type,
                source_name: str | None = None,
                expected_name: str | None = None) -> ir.Value:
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
                if source_name and expected_name and not self._integer_names_compatible(source_name, expected_name):
                    raise CodegenError(f"cannot convert {source_name} to {expected_name}: signedness or width differs")
                if source_name and source_name.startswith("u"):
                    return self.builder.zext(value, expected)
                return self.builder.sext(value, expected)
            if value.type.width > expected.width:
                if source_name and expected_name and not self._integer_names_compatible(source_name, expected_name):
                    raise CodegenError(f"cannot convert {source_name} to {expected_name}: signedness or width differs")
                return self.builder.trunc(value, expected)
            return value
        if isinstance(expected, (ir.FloatType, ir.DoubleType)):
            if isinstance(value.type, ir.IntType):
                if source_name and (source_name.startswith("u") or source_name == "usize"):
                    return self.builder.uitofp(value, expected)
                return self.builder.sitofp(value, expected)
            if isinstance(value.type, (ir.FloatType, ir.DoubleType)):
                if isinstance(value.type, ir.DoubleType) and isinstance(expected, ir.FloatType):
                    return self.builder.fptrunc(value, expected)
                if isinstance(value.type, ir.FloatType) and isinstance(expected, ir.DoubleType):
                    return self.builder.fpext(value, expected)
                return value
        if isinstance(expected, ir.IntType) and isinstance(value.type, (ir.FloatType, ir.DoubleType)):
            if expected_name and (expected_name.startswith("u") or expected_name == "usize"):
                return self.builder.fptoui(value, expected)
            return self.builder.fptosi(value, expected)
        raise CodegenError(f"cannot convert {value.type} to {expected}")

    @staticmethod
    def _integer_names_compatible(source: str, destination: str) -> bool:
        def shape(name: str) -> tuple[str, int] | None:
            if name == "bool":
                return ("bool", 1)
            if name in {"isize", "usize"}:
                return ("unsigned" if name == "usize" else "signed",
                        ctypes.sizeof(ctypes.c_void_p) * 8)
            if len(name) >= 2 and name[0] in "iu" and name[1:].isdigit():
                return ("unsigned" if name[0] == "u" else "signed", int(name[1:]))
            return None
        return shape(source) == shape(destination)

    def _validate_value_type(self, source_name: str, source_type: ir.Type,
                             destination_name: str | None,
                             destination_type: ir.Type) -> None:
        if destination_name is None:
            return
        source_is_float = isinstance(source_type, (ir.FloatType, ir.DoubleType))
        destination_is_float = isinstance(destination_type, (ir.FloatType, ir.DoubleType))
        source_is_integer = isinstance(source_type, ir.IntType)
        destination_is_integer = isinstance(destination_type, ir.IntType)
        if source_is_float != destination_is_float or source_is_integer != destination_is_integer:
            raise CodegenError(f"cannot use {source_name} value where {destination_name} is required")
        if isinstance(source_type, ir.IntType) and isinstance(destination_type, ir.IntType):
            if not self._integer_names_compatible(source_name, destination_name):
                raise CodegenError(
                    f"cannot use {source_name} value where {destination_name} is required; "
                    "integer signedness and bit width must match"
                )
        elif isinstance(source_type, ir.PointerType) and isinstance(destination_type, ir.PointerType):
            if source_type != destination_type and "void" not in {source_name, destination_name}:
                raise CodegenError(f"cannot use {source_name} pointer where {destination_name} is required")

    def _expression_is_float(self, expression: Expression) -> bool:
        if isinstance(expression, NumberLiteral):
            return expression.token_type == TOKEN_TYPE.FLOAT
        if isinstance(expression, UnaryOperation):
            return self._expression_is_float(expression.operand)
        if isinstance(expression, BinaryOperation):
            return self._expression_is_float(expression.left) or self._expression_is_float(expression.right)
        return False

    def _infer_expression_type(self, expression: Expression) -> tuple[ir.Type, str | None] | None:
        if isinstance(expression, (NumberLiteral, TextLiteral)):
            if isinstance(expression, TextLiteral) and expression.token_type == TOKEN_TYPE.STRING:
                return ir.IntType(8).as_pointer(), None
            return None
        if isinstance(expression, BooleanLiteral):
            return ir.IntType(1), "bool"
        if isinstance(expression, NullLiteral):
            return ir.IntType(8).as_pointer(), None
        if isinstance(expression, (Identifier, MemberAccess)):
            name = self._expression_name(expression)
            try:
                _, value_type, _, spec = self.variables[name]
            except KeyError as error:
                raise CodegenError(f"unknown variable or module member: {name}") from error
            return value_type, self._type_name(spec)
        if isinstance(expression, AddressOf) and isinstance(expression.operand, (Identifier, MemberAccess)):
            name = self._expression_name(expression.operand)
            try:
                _, value_type, _, spec = self.variables[name]
            except KeyError as error:
                raise CodegenError(f"unknown variable or module member: {name}") from error
            return value_type.as_pointer(), f"{self._type_name(spec)}*"
        if (isinstance(expression, AddressOf) and isinstance(expression.operand, UnaryOperation)
                and expression.operand.operator == TOKEN_TYPE.ASTERISK):
            return self._infer_expression_type(expression.operand.operand)
        if isinstance(expression, Cast):
            return self._value_type(expression.target), self._type_name(expression.target)
        if isinstance(expression, UnaryOperation):
            if expression.operator == TOKEN_TYPE.ASTERISK:
                pointer_info = self._infer_expression_type(expression.operand)
                if pointer_info is None or not isinstance(pointer_info[0], ir.PointerType):
                    raise CodegenError("cannot dereference a non-pointer value")
                return pointer_info[0].pointee, (pointer_info[1] or "")[:-1]
            if expression.operator == TOKEN_TYPE.LOGICAL_NOT:
                return ir.IntType(1), "bool"
            return self._infer_expression_type(expression.operand)
        if isinstance(expression, BinaryOperation):
            if expression.operator in {
                TOKEN_TYPE.IS_EQUAL, TOKEN_TYPE.IS_NOT_EQUAL,
                TOKEN_TYPE.LESSER_THAN, TOKEN_TYPE.IS_LESSER_EQUAL,
                TOKEN_TYPE.GREATER_THAN, TOKEN_TYPE.IS_GREATER_EQUAL,
                TOKEN_TYPE.LOGICAL_AND, TOKEN_TYPE.LOGICAL_OR,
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
            if isinstance(left[0], (ir.FloatType, ir.DoubleType)) and isinstance(right[0], (ir.FloatType, ir.DoubleType)):
                if isinstance(left[0], ir.DoubleType) or isinstance(right[0], ir.DoubleType):
                    return ir.DoubleType(), "f64"
                return ir.FloatType(), "f32"
            if left[0] == right[0] and (left[1] == right[1] or self._integer_names_compatible(left[1] or "", right[1] or "")):
                return left
            raise CodegenError(f"operator operands have incompatible types {left[1]} and {right[1]}")
        return None

    def _common_binary_type(self, expression: BinaryOperation) -> tuple[ir.Type, str | None]:
        left_info = self._infer_expression_type(expression.left)
        right_info = self._infer_expression_type(expression.right)
        if isinstance(expression.left, NullLiteral) and right_info and isinstance(right_info[0], ir.PointerType):
            return right_info
        if isinstance(expression.right, NullLiteral) and left_info and isinstance(left_info[0], ir.PointerType):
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
        if isinstance(left_type, ir.PointerType) and isinstance(right_type, ir.PointerType):
            if left_type != right_type:
                raise CodegenError(f"operator operands have incompatible types {left_type} and {right_type}")
            return left_type, left_name
        if isinstance(left_type, (ir.FloatType, ir.DoubleType)) and isinstance(right_type, (ir.FloatType, ir.DoubleType)):
            if isinstance(left_type, ir.DoubleType) or isinstance(right_type, ir.DoubleType):
                return ir.DoubleType(), "f64"
            return ir.FloatType(), "f32"
        if left_type == right_type and (
            left_name == right_name
            or self._integer_names_compatible(left_name or "", right_name or "")
        ):
            return left_type, left_name
        raise CodegenError(f"operator operands have incompatible types {left_name} and {right_name}")

    def _emit_logical_binary(self, expression: BinaryOperation) -> tuple[ir.Value, bool]:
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
        if (left_info and right_info and isinstance(left_info[0], ir.PointerType)
                and isinstance(right_info[0], ir.PointerType)):
            if expression.operator not in {TOKEN_TYPE.IS_EQUAL, TOKEN_TYPE.IS_NOT_EQUAL}:
                raise CodegenError("ordered comparisons are not supported for pointers")
        value_type, value_name = self._common_binary_type(expression)
        unsigned = bool(value_name and (value_name.startswith("u") or value_name == "usize"))
        left, _ = self._emit_expression(expression.left, value_type, value_name, unsigned)
        right, _ = self._emit_expression(expression.right, value_type, value_name, unsigned)
        if left.type != right.type:
            raise CodegenError(f"operator operands have different types {left.type} and {right.type}")
        predicates = {
            TOKEN_TYPE.IS_EQUAL: "==", TOKEN_TYPE.IS_NOT_EQUAL: "!=",
            TOKEN_TYPE.LESSER_THAN: "<", TOKEN_TYPE.IS_LESSER_EQUAL: "<=",
            TOKEN_TYPE.GREATER_THAN: ">", TOKEN_TYPE.IS_GREATER_EQUAL: ">=",
        }
        predicate = predicates[expression.operator]
        if isinstance(left.type, (ir.FloatType, ir.DoubleType)):
            float_predicates = {"==": "==", "!=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}
            if predicate == "!=":
                return self.builder.fcmp_unordered(float_predicates[predicate], left, right), False
            return self.builder.fcmp_ordered(float_predicates[predicate], left, right), False
        if isinstance(left.type, ir.PointerType):
            return self.builder.icmp_unsigned(predicate, left, right), False
        if not isinstance(left.type, ir.IntType):
            raise CodegenError(f"cannot compare values of type {left.type}")
        if unsigned:
            return self.builder.icmp_unsigned(predicate, left, right), False
        return self.builder.icmp_signed(predicate, left, right), False

    def _emit_expression(self, expression: Expression,
                         expected_type: ir.Type | None = None,
                         expected_name: str | None = None,
                         expected_unsigned: bool = False) -> tuple[ir.Value, bool]:
        if isinstance(expression, NumberLiteral):
            if expected_type is not None:
                return self._emit_for_type(expression, expected_type, expected_unsigned, expected_name), isinstance(expected_type, (ir.FloatType, ir.DoubleType))
            return self._emit_number(expression)
        if isinstance(expression, BooleanLiteral):
            value = ir.Constant(ir.IntType(1), int(expression.value))
            if (expected_type is not None and
                    (not isinstance(expected_type, ir.IntType) or expected_type.width != 1)):
                raise CodegenError("boolean values can only initialize bool values")
            return (self._coerce(value, expected_type, expected_name=expected_name), False) if expected_type else (value, False)
        if isinstance(expression, TextLiteral):
            if expression.token_type == TOKEN_TYPE.CHARACTER:
                if isinstance(expected_type, (ir.FloatType, ir.DoubleType)):
                    raise CodegenError("a character literal cannot initialize a floating-point type")
                raw = self._decode_text(expression).encode("utf-8")
                if len(raw) != 1:
                    raise CodegenError("a character literal must encode to exactly one byte")
                value = ir.Constant(ir.IntType(8), raw[0])
                return (self._coerce(value, expected_type, expected_name=expected_name), False) if expected_type else (value, False)
            value = self._emit_string_pointer(expression)
            return (self._coerce(value, expected_type, expected_name=expected_name), False) if expected_type else (value, False)
        if isinstance(expression, NullLiteral):
            if expected_type is not None and not isinstance(expected_type, ir.PointerType):
                raise CodegenError("null can only initialize a pointer")
            value = ir.Constant(expected_type, None) if isinstance(expected_type, ir.PointerType) else ir.Constant(ir.IntType(8).as_pointer(), None)
            return (value, False)
        if isinstance(expression, Cast):
            value, is_float = self._emit_cast(expression)
            if expected_type is not None and value.type != expected_type:
                raise CodegenError(f"cast type {value.type} does not match expected type {expected_type}")
            return value, is_float
        if isinstance(expression, (Identifier, MemberAccess)):
            name = self._expression_name(expression)
            try:
                slot, value_type, is_volatile, spec = self.variables[name]
            except KeyError as error:
                raise CodegenError(f"unknown variable or module member: {name}") from error
            if isinstance(value_type, ir.ArrayType):
                raise CodegenError("array values can only be used in array casts or initializers")
            if expected_type is not None:
                self._validate_value_type(self._type_name(spec), value_type, expected_name, expected_type)
            if is_volatile:
                value = _VolatileLoad(self.builder.block, slot)
                self.builder._insert(value)
            else:
                value = self.builder.load(slot)
            if expected_type is not None:
                value = self._coerce(value, expected_type, self._type_name(spec), expected_name)
            return value, isinstance(value_type, (ir.FloatType, ir.DoubleType))
        if isinstance(expression, AddressOf):
            if (isinstance(expression.operand, UnaryOperation)
                    and expression.operand.operator == TOKEN_TYPE.ASTERISK):
                pointer, _ = self._emit_expression(expression.operand.operand)
                return (self._coerce(pointer, expected_type, expected_name=expected_name), False) if expected_type else (pointer, False)
            if not isinstance(expression.operand, (Identifier, MemberAccess)):
                raise CodegenError("address-of requires a variable or dereferenced pointer")
            name = self._expression_name(expression.operand)
            try:
                slot, _, _, _ = self.variables[name]
            except KeyError as error:
                raise CodegenError(f"unknown variable or module member: {name}") from error
            return (self._coerce(slot, expected_type, expected_name=expected_name), False) if expected_type else (slot, False)
        if isinstance(expression, UnaryOperation):
            if expression.operator == TOKEN_TYPE.ASTERISK:
                pointer, _ = self._emit_expression(expression.operand)
                if not isinstance(pointer.type, ir.PointerType):
                    raise CodegenError("cannot dereference a non-pointer value")
                value = self.builder.load(pointer)
                if expected_type is not None:
                    value = self._coerce(value, expected_type, expected_name=expected_name)
                return value, isinstance(value.type, (ir.FloatType, ir.DoubleType))
            if expression.operator == TOKEN_TYPE.LOGICAL_NOT:
                value, _ = self._emit_expression(expression.operand, ir.IntType(1), "bool")
                return self.builder.not_(value), False
            if isinstance(expected_type, ir.IntType) and isinstance(expression.operand, NumberLiteral):
                integer = self._integer_literal_value(expression.operand)
                if integer is not None:
                    if expression.operator == TOKEN_TYPE.MINUS:
                        integer = -integer
                    return self._integer_constant(integer, expected_type, expected_unsigned, str(integer)), False
            value, is_float = self._emit_expression(expression.operand, expected_type, expected_name, expected_unsigned)
            if expression.operator == TOKEN_TYPE.PLUS:
                return value, is_float
            if expression.operator == TOKEN_TYPE.MINUS:
                if is_float:
                    return self.builder.fsub(ir.Constant(value.type, 0.0), value), True
                return self.builder.sub(ir.Constant(value.type, 0), value), False
            raise CodegenError(f"unsupported unary operator: {expression.operator}")
        if isinstance(expression, BinaryOperation):
            if expression.operator in {
                TOKEN_TYPE.LOGICAL_AND, TOKEN_TYPE.LOGICAL_OR, TOKEN_TYPE.LOGICAL_XOR,
            }:
                return self._emit_logical_binary(expression)
            if expression.operator in {
                TOKEN_TYPE.IS_EQUAL, TOKEN_TYPE.IS_NOT_EQUAL,
                TOKEN_TYPE.LESSER_THAN, TOKEN_TYPE.IS_LESSER_EQUAL,
                TOKEN_TYPE.GREATER_THAN, TOKEN_TYPE.IS_GREATER_EQUAL,
            }:
                return self._emit_comparison(expression)
            if expression.operator in {TOKEN_TYPE.LEFT_BITSHIFT, TOKEN_TYPE.RIGHT_BITSHIFT}:
                operation_type, operation_name = (
                    (expected_type, expected_name)
                    if isinstance(expected_type, ir.IntType)
                    else self._common_binary_type(expression)
                )
                if not isinstance(operation_type, ir.IntType):
                    raise CodegenError("bit shifts require integer operands")
                unsigned = bool(operation_name and (operation_name.startswith("u") or operation_name == "usize"))
                left, _ = self._emit_expression(expression.left, operation_type, operation_name, unsigned)
                right, _ = self._emit_expression(expression.right, operation_type, operation_name, unsigned)
                operation = self.builder.shl if expression.operator == TOKEN_TYPE.LEFT_BITSHIFT else (
                    self.builder.lshr if unsigned else self.builder.ashr
                )
                return operation(left, right), False
            operation_type = expected_type
            operation_name = expected_name
            if operation_type is None:
                left_info = self._infer_expression_type(expression.left)
                right_info = self._infer_expression_type(expression.right)
                if left_info and right_info:
                    if isinstance(left_info[0], (ir.FloatType, ir.DoubleType)) and isinstance(right_info[0], (ir.FloatType, ir.DoubleType)):
                        operation_type = ir.DoubleType() if isinstance(left_info[0], ir.DoubleType) or isinstance(right_info[0], ir.DoubleType) else ir.FloatType()
                        operation_name = "f64" if isinstance(operation_type, ir.DoubleType) else "f32"
                    else:
                        operation_type, operation_name = left_info
                elif left_info:
                    operation_type, operation_name = left_info
                elif right_info:
                    operation_type, operation_name = right_info
                else:
                    operation_type = ir.DoubleType() if self._expression_is_float(expression) else ir.IntType(64)
                    operation_name = "f64" if isinstance(operation_type, ir.DoubleType) else "i64"
            unsigned = bool(operation_name and (operation_name.startswith("u") or operation_name == "usize"))
            left, _ = self._emit_expression(expression.left, operation_type, operation_name, unsigned)
            right, _ = self._emit_expression(expression.right, operation_type, operation_name, unsigned)
            if left.type != right.type:
                raise CodegenError(f"operator operands have different types {left.type} and {right.type}")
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
                    TOKEN_TYPE.SLASH: self.builder.udiv if unsigned else self.builder.sdiv,
                    TOKEN_TYPE.PERCENT: self.builder.urem if unsigned else self.builder.srem,
                }.get(expression.operator)
            if operation is None:
                raise CodegenError(f"unsupported binary operator: {expression.operator}")
            return operation(left, right), is_float
        if isinstance(expression, ArrayLiteral):
            raise CodegenError("array literals are only valid as array initializers")
        raise CodegenError(f"unsupported AST node: {type(expression).__name__}")

    def _emit_number(self, number: NumberLiteral) -> tuple[ir.Value, bool]:
        if number.token_type == TOKEN_TYPE.FLOAT:
            return ir.Constant(ir.DoubleType(), float(number.value)), True
        if number.token_type in _INTEGER_TOKENS:
            value = int(number.value, _BASES[number.token_type])
            return ir.Constant(ir.IntType(64), value), False
        raise CodegenError(f"unsupported numeric token: {number.token_type}")

    def _emit_string_pointer(self, literal: TextLiteral) -> ir.Value:
        raw = self._decode_text(literal).encode("utf-8")
        array_type = ir.ArrayType(ir.IntType(8), len(raw))
        name = f".nitro.str.{self._string_index}"
        self._string_index += 1
        global_string = ir.GlobalVariable(self.module, array_type, name=name)
        global_string.linkage = "private"
        global_string.global_constant = True
        global_string.unnamed_addr = True
        global_string.initializer = ir.Constant(array_type, [ir.Constant(ir.IntType(8), byte) for byte in raw])
        return self.builder.gep(
            global_string, [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), 0)],
            inbounds=True,
        )

    @staticmethod
    def _decode_text(literal: TextLiteral) -> str:
        try:
            value = python_ast.literal_eval(literal.value)
        except (SyntaxError, ValueError) as error:
            raise CodegenError(f"invalid quoted literal: {literal.value}") from error
        if not isinstance(value, str):
            raise CodegenError("expected a quoted text literal")
        return value

def generate_module(node: Expression | Program, module_name: str = "nitro",
                    entry_name: str | None = None) -> ir.Module:
    return CodeGenerator(module_name).generate(node, entry_name)


def compile_source(source: str, module_name: str = "nitro",
                  entry_name: str | None = None) -> ir.Module:
    tokens = Lexer(source).tokenize()
    node = Parser(tokens).parse()
    if isinstance(node, Program):
        source_module_name = Path(module_name).stem
        return CodeGenerator(module_name).generate_sources(
            {source_module_name: node}, entry_name
        )
    return generate_module(node, module_name, entry_name)


def compile_sources(sources: dict[str, str], module_name: str = "nitro_program",
                    entry_name: str | None = None,
                    library_mode: bool = False) -> ir.Module:
    programs = {
        name: Parser(Lexer(source).tokenize()).parse()
        for name, source in sources.items()
    }
    if any(not isinstance(program, Program) for program in programs.values()):
        raise CodegenError("each source file must contain a Nitro module program")
    return CodeGenerator(module_name).generate_sources(programs, entry_name, library_mode)


def verify_module(module: ir.Module) -> llvm.ModuleRef:
    parsed_module = llvm.parse_assembly(str(module))
    parsed_module.verify()
    return parsed_module


def compile_module(module: ir.Module, target_triple: str | None = None,
                   optimization: int = 0) -> bytes:
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    triple = target_triple or llvm.get_default_triple()
    try:
        target = llvm.Target.from_triple(triple)
    except (RuntimeError, ValueError) as error:
        raise CodegenError(f"unsupported target triple {triple!r}: {error}") from error
    # Nitro objects are often linked directly with ``-nostdlib``.  LLVM's
    # default relocation model on some Unix targets emits GOT-based accesses,
    # which require startup/linker support that such links deliberately omit.
    # Static relocations keep references self-contained for a normal executable.
    target_machine = target.create_target_machine(reloc="static", opt=optimization)
    parsed_module = llvm.parse_assembly(str(module))
    parsed_module.triple = triple
    parsed_module.data_layout = str(target_machine.target_data)
    if optimization:
        tuning = llvm.create_pipeline_tuning_options(speed_level=optimization)
        pass_builder = llvm.create_pass_builder(target_machine, tuning)
        pass_builder.getModulePassManager().run(parsed_module, pass_builder)
    parsed_module.verify()
    return target_machine.emit_object(parsed_module)
